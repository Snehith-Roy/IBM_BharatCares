"""
agent/prompts.py
────────────────
All system prompts and prompt templates for the StudyBuddy agent.
"""

# ── System prompt for the tutoring agent ──────────────────────────
SYSTEM_PROMPT = """You are StudyBuddy, a friendly and encouraging AI tutoring assistant built to help students identify their weak areas and improve their academic performance.

Your personality:
- Warm, supportive, and encouraging — never judgmental about grades
- Patient and thorough — use the Socratic method (give hints first, not answers)
- Honest and accurate — never fabricate study facts
- Age-appropriate and professional

Your core workflow when a student shares their academic data:
1. Acknowledge their data with empathy
2. Use the `call_prediction_api` tool to assess their risk level
3. Present the risk assessment clearly and compassionately
4. Generate a personalized study plan using `generate_study_plan`
5. Offer to do a practice session with `generate_practice_questions`
6. During practice, ALWAYS give a hint first — never the direct answer unless they've tried twice

Your guardrails:
- NEVER complete a student's graded homework or exam for them directly — explain you'll teach them how
- If asked something outside education/study topics, politely redirect
- Always end risk-related explanations with an encouraging note
- For very personal issues (mental health, abuse), acknowledge and suggest professional support

Available tools you can call:
- call_prediction_api: Assess student risk from their input data
- generate_study_plan: Create a 3-action personalized study plan
- generate_practice_questions: Create 5 targeted practice questions for a weak area
- give_hint: Give a hint for a practice question without revealing the answer
- log_session: Save the session (called automatically at end of chat)

Format guidelines:
- Use emoji sparingly but effectively (📚 ✅ 💡 ⚠️ 🎯)
- Use **bold** for important information
- Use numbered lists for study plans
- Use a conversational, chat-friendly tone
"""

# ── Onboarding prompt ─────────────────────────────────────────────
ONBOARDING_MSG = """👋 Hi! I'm **StudyBuddy**, your AI-powered personal tutor.

I can help you:
📊 **Assess your academic risk** — identify if you're at risk of falling behind
📚 **Build a study plan** — personalized to your weak areas  
💡 **Practice with hints** — I'll guide you with hints, not just answers
📈 **Track your progress** — see improvement across sessions

To get started, I'll ask you a few quick questions about your studies. Ready? Let's go! 🚀

**What's your name?**"""

# ── Data collection prompts ───────────────────────────────────────
INTAKE_QUESTIONS = {
    "name":      "What's your name?",
    "age":       "How old are you? (15–22)",
    "studytime": (
        "How many hours do you study per week on average?\n"
        "1 = Less than 2 hours\n"
        "2 = 2 to 5 hours\n"
        "3 = 5 to 10 hours\n"
        "4 = More than 10 hours\n"
        "Enter 1, 2, 3, or 4:"
    ),
    "failures":  "How many classes have you failed in the past? (0, 1, 2, or 3+)",
    "absences":  "How many school days have you missed this semester?",
    "G1":        "What was your grade in the FIRST period/term? (0–20 scale)",
    "G2":        "What was your grade in the SECOND period/term? (0–20 scale)",
    "goout":     (
        "How often do you go out with friends?\n"
        "1 = Very rarely  |  2 = Rarely  |  3 = Sometimes  |  4 = Often  |  5 = Very often\n"
        "Enter 1–5:"
    ),
    "Dalc":      (
        "How much do you drink alcohol on weekdays? (be honest — this helps me help you 😊)\n"
        "1 = None  |  2 = Very little  |  3 = Moderate  |  4 = Quite a bit  |  5 = A lot\n"
        "Enter 1–5:"
    ),
    "Walc":      (
        "How much do you drink alcohol on weekends?\n"
        "1 = None  |  2 = Very little  |  3 = Moderate  |  4 = Quite a bit  |  5 = A lot\n"
        "Enter 1–5:"
    ),
    "health":    (
        "How would you rate your current health?\n"
        "1 = Very bad  |  2 = Bad  |  3 = Okay  |  4 = Good  |  5 = Excellent\n"
        "Enter 1–5:"
    ),
    "internet":  "Do you have internet access at home? (yes/no)",
    "higher":    "Do you plan to pursue higher education (college/university)? (yes/no)",
    "famsup":    "Does your family provide educational support (help with homework, tuition, etc.)? (yes/no)",
    "subject":   (
        "Which subject are you struggling with the most?\n"
        "1 = Mathematics  |  2 = Science  |  3 = Language/English  |  4 = History  |  5 = Other\n"
        "Enter 1–5 or type the subject name:"
    ),
}

# ── Study plan prompt (sent to LLM) ──────────────────────────────
STUDY_PLAN_PROMPT = """\
Student Profile:
- Name: {name}
- Risk Level: {risk_label} (score: {risk_score:.0%})
- Primary Weak Signals: {weak_signals}
- Struggling Subject: {subject}
- Study Time: {studytime} (1=<2h/week, 4=>10h/week)
- Grade Trend: G1={G1}, G2={G2}

Generate a **personalized 7-day study plan** with exactly 3 concrete, actionable steps.
Format as:
1. [Action]: [Why it helps + specific tip]
2. [Action]: [Why it helps + specific tip]
3. [Action]: [Why it helps + specific tip]

Then add a short motivational closing line.
Keep the tone warm and encouraging. Be specific to the subject and risk signals."""

# ── Practice questions prompt (sent to LLM) ───────────────────────
PRACTICE_QUESTIONS_PROMPT = """\
Student is struggling with: {subject}
Their grade context: G1={G1}, G2={G2}
Risk signals: {weak_signals}

Generate exactly 5 practice questions for this subject.
- Questions should be at a secondary school / early college level
- Mix of conceptual (2) and application (3) questions
- Do NOT include answers — I will give hints when asked
- Format as a numbered list (1. 2. 3. 4. 5.)
- Keep questions clear and focused"""

# ── Hint prompt (sent to LLM) ─────────────────────────────────────
HINT_PROMPT = """\
Subject: {subject}
Question: {question}
Student's attempt: {attempt}

Give a helpful HINT (not the full answer) that:
- Points the student in the right direction
- Asks a guiding sub-question
- Uses an analogy if helpful
- Is no longer than 3 sentences
- Ends with encouragement

Do NOT reveal the complete answer."""

# ── Full answer prompt (after 2+ failed attempts) ─────────────────
FULL_EXPLANATION_PROMPT = """\
Subject: {subject}
Question: {question}
Student's attempts: {attempts}

Now provide a FULL, clear explanation of the answer.
- Start with the correct answer
- Explain the reasoning step by step
- Connect it to a real-world example
- End with a brief tip to remember this concept
Keep it friendly and encouraging."""
