"""
agent/agent.py
──────────────
Core StudyBuddy agent using watsonx.ai Granite as the reasoning LLM.
Falls back gracefully to a rule-based response if the LLM is unavailable.

Architecture:
  - Conversation state managed by SessionStore
  - LLM calls routed through WatsonxClient (or FallbackLLM)
  - Tools: call_prediction_api, generate_study_plan,
            generate_practice_questions, give_hint
"""

import os, json, requests, logging
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

from .session_store import SessionStore
from .prompts import (
    SYSTEM_PROMPT, INTAKE_QUESTIONS, STUDY_PLAN_PROMPT,
    PRACTICE_QUESTIONS_PROMPT, HINT_PROMPT, FULL_EXPLANATION_PROMPT,
    ONBOARDING_MSG,
)

# ── Load env ───────────────────────────────────────────────────────
ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(ENV_PATH)

API_BASE_URL     = os.getenv("API_BASE_URL", "http://localhost:8000")
WATSONX_API_KEY  = os.getenv("WATSONX_API_KEY", "")
WATSONX_PROJECT  = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_URL      = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

log = logging.getLogger("studybuddy.agent")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

SUBJECT_MAP = {
    "1": "Mathematics", "2": "Science", "3": "Language/English",
    "4": "History", "5": "Other",
    "mathematics": "Mathematics", "math": "Mathematics", "maths": "Mathematics",
    "science": "Science", "language": "Language/English", "english": "Language/English",
    "history": "History",
}

# ── LLM Client ────────────────────────────────────────────────────
class WatsonxClient:
    """Calls IBM watsonx.ai Granite text generation API."""

    MODEL_ID = "ibm/granite-13b-chat-v2"

    def __init__(self):
        self._token: Optional[str] = None
        self.available = bool(WATSONX_API_KEY and WATSONX_PROJECT)
        if not self.available:
            log.warning("[agent] watsonx.ai credentials not set — using fallback mode.")

    def _get_token(self) -> str:
        """Exchange IBM Cloud API key for IAM bearer token."""
        resp = requests.post(
            "https://iam.cloud.ibm.com/identity/token",
            data={
                "grant_type":    "urn:ibm:params:oauth:grant-type:apikey",
                "apikey":        WATSONX_API_KEY,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=15,
        )
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        return self._token

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        if not self.available:
            return self._fallback(prompt)
        try:
            token = self._get_token()
            url   = f"{WATSONX_URL}/ml/v1/text/generation?version=2023-05-29"
            payload = {
                "model_id":  self.MODEL_ID,
                "input":     f"[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n{prompt} [/INST]",
                "parameters": {
                    "decoding_method": "sample",
                    "max_new_tokens":  max_tokens,
                    "temperature":     temperature,
                    "top_p":           0.9,
                    "repetition_penalty": 1.1,
                },
                "project_id": WATSONX_PROJECT,
            }
            resp = requests.post(
                url, json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type":  "application/json",
                },
                timeout=30,
            )
            resp.raise_for_status()
            result = resp.json()
            return result["results"][0]["generated_text"].strip()
        except Exception as e:
            log.error(f"[agent] watsonx.ai call failed: {e}. Using fallback.")
            return self._fallback(prompt)

    @staticmethod
    def _fallback(prompt: str) -> str:
        """
        Rule-based fallback when watsonx.ai is unavailable.
        Returns a structured response for known prompt types.
        """
        p = prompt.lower()
        if "study plan" in p or "personalized" in p:
            return (
                "Here is your personalized 3-step study plan:\n\n"
                "1. **Daily review sessions (30 min)**: Go through your notes from the "
                "last week. Focus on topics where you scored below 60%. "
                "Use active recall — close your notes and try to summarize from memory.\n\n"
                "2. **Practice past questions**: Solve 5–10 past exam questions per "
                "subject each day. This builds exam pattern familiarity and highlights "
                "knowledge gaps quickly.\n\n"
                "3. **Study group or peer explanation**: Teach what you've learned to "
                "a friend or explain it out loud. The Feynman technique reveals "
                "exactly where your understanding breaks down.\n\n"
                "💪 You've got this! Small consistent actions lead to big results."
            )
        if "practice question" in p or "generate" in p:
            return (
                "Here are 5 practice questions:\n\n"
                "1. Explain the core concept in your own words.\n"
                "2. Give a real-world example of how this applies.\n"
                "3. What would happen if the key variable changed?\n"
                "4. Compare and contrast two related concepts.\n"
                "5. Solve this step-by-step: break the problem into smaller parts."
            )
        if "hint" in p:
            return (
                "💡 **Hint**: Think about the fundamental principle that governs this "
                "topic. What does the core definition tell you? Try breaking the "
                "problem into smaller steps — what's the first thing you need to find? "
                "You're on the right track! 🎯"
            )
        return (
            "Great question! Let me help you think through this. "
            "Start by identifying what you already know about the topic, "
            "then figure out what's missing. Would you like me to guide you step by step?"
        )


# ── Tool implementations ───────────────────────────────────────────
def call_prediction_api(intake: dict) -> dict:
    """Calls the FastAPI /predict endpoint with student intake data."""
    try:
        resp = requests.post(f"{API_BASE_URL}/predict", json=intake, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        log.warning("[agent] API server not running — using mock prediction.")
        # Deterministic mock based on intake data
        g2 = intake.get("G2", 12)
        failures = intake.get("failures", 0)
        studytime = intake.get("studytime", 2)
        risk_score = max(0.0, min(1.0,
            0.5 - (g2 - 10) * 0.03 + failures * 0.15 - (studytime - 2) * 0.05
        ))
        at_risk = risk_score >= 0.5
        signals = []
        if failures > 0: signals.append(f"Past failures ({failures}) is a strong risk factor")
        if g2 < 10: signals.append(f"Grade G2={g2}/20 is below passing threshold")
        if studytime <= 1: signals.append("Very low study time (<2h/week)")
        if not signals: signals.append("No critical risk factors detected")
        return {
            "at_risk": at_risk,
            "risk_score": round(risk_score, 4),
            "risk_label": "High Risk" if at_risk else "Low Risk",
            "weak_signals": signals[:3],
            "confidence": "Medium",
            "model_version": "mock",
        }
    except Exception as e:
        log.error(f"[agent] Prediction API error: {e}")
        return {"error": str(e)}


def generate_study_plan(llm: WatsonxClient, session: SessionStore) -> str:
    intake     = session.data.get("intake", {})
    prediction = session.data.get("prediction", {})
    subject    = intake.get("subject_name", "General Studies")

    prompt = STUDY_PLAN_PROMPT.format(
        name=session.name,
        risk_label=prediction.get("risk_label", "Unknown"),
        risk_score=prediction.get("risk_score", 0.5),
        weak_signals="; ".join(prediction.get("weak_signals", [])),
        subject=subject,
        studytime=intake.get("studytime", 2),
        G1=intake.get("G1", "?"),
        G2=intake.get("G2", "?"),
    )
    plan = llm.generate(prompt, max_tokens=400, temperature=0.6)
    session.set_study_plan(plan)
    session.add_topic(subject)
    return plan


def generate_practice_questions(llm: WatsonxClient, session: SessionStore) -> list[str]:
    intake     = session.data.get("intake", {})
    prediction = session.data.get("prediction", {})
    subject    = intake.get("subject_name", "Mathematics")

    prompt = PRACTICE_QUESTIONS_PROMPT.format(
        subject=subject,
        G1=intake.get("G1", "?"),
        G2=intake.get("G2", "?"),
        weak_signals="; ".join(prediction.get("weak_signals", [])),
    )
    raw = llm.generate(prompt, max_tokens=400, temperature=0.7)

    # Parse numbered list
    questions = []
    for line in raw.split("\n"):
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith("-")):
            q = line.lstrip("0123456789.-) ").strip()
            if q:
                questions.append(q)
    if not questions:
        questions = [raw]   # fallback: treat entire response as one question

    session.set_practice_session(questions[:5], subject)
    return questions[:5]


def give_hint(llm: WatsonxClient, session: SessionStore, attempt: str) -> str:
    ps = session.data.get("practice_session", {})
    if not ps:
        return "Please start a practice session first! Type 'practice' to begin."

    q_idx    = ps.get("current_q", 0)
    questions = ps.get("questions", [])
    if q_idx >= len(questions):
        return "You've completed all practice questions! 🎉 Great job!"

    question  = questions[q_idx]
    attempts  = session.get_attempts(q_idx)
    session.add_attempt(q_idx, attempt)
    num_attempts = len(attempts) + 1

    if num_attempts >= 3:
        # Give full explanation after 3 attempts
        prompt = FULL_EXPLANATION_PROMPT.format(
            subject=ps.get("subject", "General"),
            question=question,
            attempts=" | ".join(attempts + [attempt]),
        )
        resp = llm.generate(prompt, max_tokens=350)
        session.advance_question()
        return f"📖 **Full Explanation** (after {num_attempts} attempts):\n\n{resp}"
    else:
        prompt = HINT_PROMPT.format(
            subject=ps.get("subject", "General"),
            question=question,
            attempt=attempt,
        )
        resp = llm.generate(prompt, max_tokens=200)
        remaining = 3 - num_attempts
        return f"💡 **Hint** (attempt {num_attempts}/3):\n\n{resp}\n\n_{remaining} more attempt(s) before full explanation._"


# ── Main Agent class ───────────────────────────────────────────────
class StudyBuddyAgent:
    """
    Stateful conversational agent.
    Call `.chat(user_message)` for each turn — returns the agent's response string.
    """

    # Intake field collection order
    INTAKE_ORDER = [
        "name", "age", "studytime", "failures", "absences",
        "G1", "G2", "goout", "Dalc", "Walc", "health",
        "internet", "higher", "famsup", "subject",
    ]

    def __init__(self, session_id: Optional[str] = None):
        self.llm     = WatsonxClient()
        self.session = SessionStore(session_id)
        self.stage   = self._detect_stage()

    def _detect_stage(self) -> str:
        if not self.session.data["student_name"]:
            return "onboarding"
        if not self.session.intake_complete():
            return "intake"
        if not self.session.has_prediction():
            return "predict"
        if not self.session.data.get("study_plan"):
            return "plan"
        return "tutoring"

    # ── Public API ────────────────────────────────────────────────
    def chat(self, user_msg: str) -> str:
        user_msg = user_msg.strip()
        self.session.add_message("user", user_msg)

        # Special commands available at any stage
        response = self._handle_special_commands(user_msg)
        if response:
            self.session.add_message("assistant", response)
            self.session.save()
            return response

        # Route to appropriate stage handler
        if self.stage == "onboarding":
            response = self._handle_onboarding(user_msg)
        elif self.stage == "intake":
            response = self._handle_intake(user_msg)
        elif self.stage == "predict":
            response = self._run_prediction()
        elif self.stage == "plan":
            response = self._generate_plan()
        else:
            response = self._handle_tutoring(user_msg)

        self.session.add_message("assistant", response)
        self.session.save()
        return response

    def get_welcome(self) -> str:
        """Returns the opening message for a new session."""
        if self.stage == "onboarding":
            return ONBOARDING_MSG
        else:
            progress = self.session.get_progress_summary()
            return (
                f"Welcome back, **{self.session.name}**! 👋\n\n"
                f"**Your progress so far**: {progress}\n\n"
                "What would you like to work on today?\n"
                "- Type **'plan'** to see your study plan\n"
                "- Type **'practice'** to do practice questions\n"
                "- Type **'progress'** to see your progress\n"
                "- Or just chat with me! 💬"
            )

    # ── Stage handlers ────────────────────────────────────────────
    def _handle_special_commands(self, msg: str) -> Optional[str]:
        m = msg.lower().strip()
        if m in ("help", "?"):
            return (
                "**Available commands:**\n"
                "- **plan** — view your personalized study plan\n"
                "- **practice** — start a practice question session\n"
                "- **progress** — see your learning progress\n"
                "- **reset** — start over with a new profile\n"
                "- **hint [your answer]** — get a hint for the current question\n\n"
                "Or just chat naturally and I'll help you! 😊"
            )
        if m == "progress":
            return f"📊 **Your Progress**\n\n{self.session.get_progress_summary()}"
        if m == "plan" and self.session.data.get("study_plan"):
            return f"📚 **Your Study Plan:**\n\n{self.session.data['study_plan']}"
        if m == "practice" and self.stage == "tutoring":
            self.stage = "practice_start"
            return self._start_practice()
        return None

    def _handle_onboarding(self, msg: str) -> str:
        # Check for returning student
        existing = SessionStore.get_by_name(msg)
        if existing:
            self.session = existing
            self.stage   = "tutoring"
            progress     = self.session.get_progress_summary()
            return (
                f"Welcome back, **{self.session.name}**! 🎉\n\n"
                f"**Progress recap**: {progress}\n\n"
                "Ready to continue? Type **'practice'** to do questions "
                "or **'plan'** to review your study plan."
            )
        self.session.set_name(msg)
        self.stage = "intake"
        # Find next intake field to collect
        next_q = self._next_intake_question()
        return (
            f"Nice to meet you, **{self.session.name}**! 😊\n\n"
            "I'll ask you a few quick questions to personalise your experience. "
            "Your answers are private and only used to help you study better.\n\n"
            f"**{next_q}**"
        )

    def _handle_intake(self, msg: str) -> str:
        intake = self.session.data["intake"]
        # Determine which field we're currently collecting
        for field in self.INTAKE_ORDER[1:]:   # skip "name"
            if field not in intake:
                parsed = self._parse_intake_value(field, msg)
                if parsed is None:
                    return f"⚠️ I didn't quite catch that. {INTAKE_QUESTIONS[field]}"
                intake[field] = parsed
                if field == "subject":
                    intake["subject_name"] = SUBJECT_MAP.get(
                        str(parsed).lower(), str(parsed).title()
                    )
                self.session.set_intake(intake)

                # Check if intake is complete
                if self.session.intake_complete():
                    self.stage = "predict"
                    return (
                        f"✅ Got it! Let me analyse your profile now, **{self.session.name}** …\n\n"
                        + self._run_prediction()
                    )

                # Ask next question
                next_q = self._next_intake_question()
                return f"Got it! 👍\n\n**{next_q}**"

        # Should not reach here
        self.stage = "predict"
        return self._run_prediction()

    def _next_intake_question(self) -> str:
        intake = self.session.data["intake"]
        for field in self.INTAKE_ORDER[1:]:
            if field not in intake:
                return INTAKE_QUESTIONS[field]
        return INTAKE_QUESTIONS["subject"]

    @staticmethod
    def _parse_intake_value(field: str, msg: str):
        """Parse and validate a user's answer for a specific intake field."""
        msg = msg.strip().lower()
        try:
            if field in ("internet", "higher", "famsup"):
                if msg in ("yes", "y", "true", "1", "yeah", "yep"):
                    return True
                if msg in ("no", "n", "false", "0", "nope", "nah"):
                    return False
                return None
            val = float(msg.replace(",", "."))
            ranges = {
                "age": (15, 22), "studytime": (1, 4), "failures": (0, 4),
                "absences": (0, 93), "G1": (0, 20), "G2": (0, 20),
                "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
            }
            if field in ranges:
                lo, hi = ranges[field]
                if not (lo <= val <= hi):
                    return None
            if field not in ("G1", "G2"):
                val = int(val)
            return val
        except ValueError:
            if field == "subject":
                return msg   # accept text for subject
            return None

    def _run_prediction(self) -> str:
        intake     = self.session.data["intake"]
        api_input  = {k: v for k, v in intake.items()
                      if k in ("age","studytime","failures","absences","G1","G2",
                               "goout","Dalc","Walc","health","internet","higher","famsup")}
        prediction = call_prediction_api(api_input)

        if "error" in prediction:
            return f"⚠️ Could not run risk assessment: {prediction['error']}"

        self.session.set_prediction(prediction)
        self.stage = "plan"

        risk_label  = prediction["risk_label"]
        risk_score  = prediction["risk_score"]
        signals     = prediction.get("weak_signals", [])
        confidence  = prediction.get("confidence", "Medium")

        if prediction["at_risk"]:
            emoji = "⚠️"
            tone  = (
                "The good news: now that we know, we can make a targeted plan "
                "to turn things around! 💪"
            )
        else:
            emoji = "✅"
            tone  = "Keep up the great work! Let's make sure you stay on track."

        signal_text = "\n".join(f"  • {s}" for s in signals)
        result_msg  = (
            f"{emoji} **Risk Assessment for {self.session.name}**\n\n"
            f"**Status**: {risk_label} (confidence score: {risk_score:.0%})\n"
            f"**Model confidence**: {confidence}\n\n"
            f"**Key signals identified:**\n{signal_text}\n\n"
            f"{tone}\n\n"
            "---\n📚 Now let me build you a **personalized study plan** …\n\n"
            + self._generate_plan()
        )
        return result_msg

    def _generate_plan(self) -> str:
        plan = generate_study_plan(self.llm, self.session)
        self.stage = "tutoring"
        subject = self.session.data["intake"].get("subject_name", "your subject")
        return (
            f"**📚 Your Personalized Study Plan:**\n\n{plan}\n\n"
            "---\n"
            f"Would you like to start a **practice session** on **{subject}** now? "
            "Type **'practice'** to begin, or ask me anything about your study plan! 💬"
        )

    def _start_practice(self) -> str:
        questions = generate_practice_questions(self.llm, self.session)
        subject   = self.session.data["intake"].get("subject_name", "your subject")
        q_list    = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
        first_q   = questions[0] if questions else "Let's start!"
        return (
            f"🎯 **Practice Session — {subject}**\n\n"
            f"Here are your 5 practice questions:\n{q_list}\n\n"
            "---\n"
            f"**Let's start with Question 1:**\n\n{first_q}\n\n"
            "_Type your answer and I'll give you a hint if needed. "
            "After 3 attempts, I'll explain the full solution._"
        )

    def _handle_tutoring(self, msg: str) -> str:
        ps = self.session.data.get("practice_session", {})

        # If in active practice, treat message as an attempt
        if ps and ps.get("current_q", 0) < len(ps.get("questions", [])):
            m = msg.lower()
            if m.startswith("hint"):
                attempt = msg[4:].strip() or "I'm not sure"
            else:
                attempt = msg
            response = give_hint(self.llm, self.session, attempt)

            # If we just advanced, show next question
            new_idx = self.session.data["practice_session"].get("current_q", 0)
            qs      = ps.get("questions", [])
            if new_idx < len(qs) and "\n\n📖" in response:
                next_q = qs[new_idx]
                response += (
                    f"\n\n---\n**Question {new_idx + 1}:**\n\n{next_q}"
                )
            elif new_idx >= len(qs):
                response += (
                    "\n\n🎉 **You've completed all practice questions!**\n"
                    "How confident do you feel now? Rate yourself 1–5 ⭐"
                )
                self.stage = "tutoring"
            return response

        # Check for confidence rating (1–5) after completing practice
        try:
            score = int(msg.strip())
            if 1 <= score <= 5:
                self.session.record_confidence(score)
                emoji = ["😔","😕","😊","😄","🌟"][score - 1]
                return (
                    f"Thanks for rating! {emoji} **{score}/5** recorded.\n\n"
                    f"{self.session.get_progress_summary()}\n\n"
                    "Keep going — consistency is everything! Type **'practice'** "
                    "for another round or **'plan'** to review your strategy. 📚"
                )
        except ValueError:
            pass

        # General LLM chat for study-related questions
        if any(bad in msg.lower() for bad in [
            "do my homework", "write my essay", "solve my exam", "give me answers"
        ]):
            return (
                "😊 I totally understand the pressure, but I work best as your **teacher**, "
                "not your ghostwriter! Doing it for you won't help you remember it for exams.\n\n"
                "How about we **work through it together**? "
                "Tell me which part you're stuck on and I'll guide you step by step! 🎯"
            )

        prompt = (
            f"Student {self.session.name} asks: \"{msg}\"\n\n"
            f"Context: They are studying {self.session.data['intake'].get('subject_name', 'general subjects')}. "
            f"Risk assessment: {self.session.data.get('prediction', {}).get('risk_label', 'unknown')}.\n\n"
            "Respond as StudyBuddy — helpful, encouraging, and educational."
        )
        return self.llm.generate(prompt, max_tokens=300, temperature=0.7)
