"""
agent/session_store.py
──────────────────────
Manages per-student session data across conversation turns.
Sessions are persisted to logs/sessions.json.
"""

import json, uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

LOGS_DIR = Path(__file__).parent.parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)
SESSION_FILE = LOGS_DIR / "sessions.json"


def _load_all() -> dict:
    if SESSION_FILE.exists():
        try:
            return json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_all(data: dict) -> None:
    SESSION_FILE.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )


class SessionStore:
    """
    A lightweight in-process session manager.
    Each student gets a session_id. Sessions survive across restarts (disk-backed).
    """

    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        all_sessions   = _load_all()
        existing       = all_sessions.get(self.session_id, {})

        self.data: dict[str, Any] = {
            "session_id":       self.session_id,
            "created_at":       existing.get("created_at", datetime.now().isoformat()),
            "last_updated":     datetime.now().isoformat(),
            "student_name":     existing.get("student_name", ""),
            "intake":           existing.get("intake", {}),          # raw student inputs
            "prediction":       existing.get("prediction", {}),      # ML prediction result
            "study_plan":       existing.get("study_plan", ""),
            "practice_session": existing.get("practice_session", {}), # questions + attempts
            "messages":         existing.get("messages", []),         # full conversation log
            "topics_covered":   existing.get("topics_covered", []),
            "self_confidence":  existing.get("self_confidence", []),  # list of scores over sessions
            "previous_sessions": existing.get("previous_sessions", []),
        }

    # ── Getters / setters ─────────────────────────────────────────
    @property
    def name(self) -> str:
        return self.data["student_name"] or "Student"

    def set_name(self, name: str):
        self.data["student_name"] = name.strip().title()

    def set_intake(self, intake: dict):
        self.data["intake"] = intake

    def set_prediction(self, prediction: dict):
        self.data["prediction"] = prediction

    def set_study_plan(self, plan: str):
        self.data["study_plan"] = plan

    def add_message(self, role: str, content: str):
        self.data["messages"].append({
            "role":      role,
            "content":   content,
            "timestamp": datetime.now().isoformat(),
        })

    def get_messages(self) -> list[dict]:
        return self.data["messages"]

    def set_practice_session(self, questions: list[str], subject: str):
        self.data["practice_session"] = {
            "subject":   subject,
            "questions": questions,
            "attempts":  {str(i): [] for i in range(len(questions))},
            "current_q": 0,
        }

    def add_attempt(self, q_index: int, attempt: str):
        ps = self.data["practice_session"]
        ps["attempts"][str(q_index)].append(attempt)

    def get_attempts(self, q_index: int) -> list[str]:
        ps = self.data.get("practice_session", {})
        return ps.get("attempts", {}).get(str(q_index), [])

    def get_current_question(self) -> Optional[str]:
        ps = self.data.get("practice_session", {})
        if not ps:
            return None
        idx  = ps.get("current_q", 0)
        qs   = ps.get("questions", [])
        return qs[idx] if idx < len(qs) else None

    def advance_question(self):
        ps = self.data.get("practice_session", {})
        if ps:
            ps["current_q"] = ps.get("current_q", 0) + 1

    def add_topic(self, topic: str):
        if topic not in self.data["topics_covered"]:
            self.data["topics_covered"].append(topic)

    def record_confidence(self, score: int):
        """Student self-rates confidence 1–5 at end of session."""
        self.data["self_confidence"].append({
            "score": score,
            "date":  datetime.now().isoformat(),
        })

    def has_intake(self) -> bool:
        return bool(self.data.get("intake"))

    def has_prediction(self) -> bool:
        return bool(self.data.get("prediction"))

    def intake_complete(self) -> bool:
        required = ["age","studytime","failures","absences","G1","G2",
                    "goout","Dalc","Walc","health","internet","higher","famsup"]
        return all(k in self.data["intake"] for k in required)

    def get_progress_summary(self) -> str:
        confidence_scores = self.data.get("self_confidence", [])
        topics            = self.data.get("topics_covered", [])
        if not confidence_scores:
            return "This is your first session — let's establish a baseline! 🚀"

        latest  = confidence_scores[-1]["score"]
        oldest  = confidence_scores[0]["score"]
        delta   = latest - oldest
        trend   = "📈 improving" if delta > 0 else ("📉 declining" if delta < 0 else "→ stable")
        return (
            f"You've done {len(confidence_scores)} session(s). "
            f"Confidence trend: {trend} ({oldest} → {latest}/5). "
            f"Topics covered: {', '.join(topics) if topics else 'none yet'}."
        )

    # ── Persistence ───────────────────────────────────────────────
    def save(self):
        self.data["last_updated"] = datetime.now().isoformat()
        all_sessions = _load_all()
        all_sessions[self.session_id] = self.data
        _save_all(all_sessions)

    @classmethod
    def list_sessions(cls) -> list[dict]:
        all_sessions = _load_all()
        return [
            {
                "session_id":    sid,
                "student_name":  s.get("student_name", "Unknown"),
                "last_updated":  s.get("last_updated", ""),
                "sessions_done": len(s.get("self_confidence", [])),
            }
            for sid, s in all_sessions.items()
        ]

    @classmethod
    def get_by_name(cls, name: str) -> Optional["SessionStore"]:
        """Find existing session for a returning student by name."""
        all_sessions = _load_all()
        name_lower   = name.strip().lower()
        for sid, s in all_sessions.items():
            if s.get("student_name", "").lower() == name_lower:
                return cls(session_id=sid)
        return None
