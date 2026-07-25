"""
ui/app.py
─────────
StudyBuddy – Streamlit Chat UI
IBM SkillsBuild AI Agent Internship (SDG 4: Quality Education)
"""

import sys, json, time
from pathlib import Path

import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import StudyBuddyAgent
from agent.session_store import SessionStore

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="StudyBuddy – AI Tutoring Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700&display=swap');

/* ── Root & background ─────────────────────────────────────────── */
:root {
  --primary:     #6C63FF;
  --primary-d:   #5a52d5;
  --secondary:   #00D4AA;
  --accent:      #FF6B6B;
  --bg-dark:     #0F1117;
  --bg-card:     #1A1D2E;
  --bg-card2:    #21253A;
  --text-main:   #E8EAF6;
  --text-sub:    #9196B0;
  --border:      rgba(108,99,255,0.25);
  --shadow:      0 8px 32px rgba(0,0,0,0.4);
  --radius:      16px;
  --radius-sm:   10px;
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
  background-color: var(--bg-dark) !important;
  color: var(--text-main) !important;
}

.stApp { background: var(--bg-dark); }

/* ── Hide default streamlit chrome ─────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1rem 2rem !important; max-width: 100% !important; }

/* ── Sidebar ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--bg-card) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-main) !important; }

/* ── Header banner ──────────────────────────────────────────────── */
.studybuddy-header {
  background: linear-gradient(135deg, #6C63FF 0%, #00D4AA 60%, #FF6B6B 100%);
  border-radius: var(--radius);
  padding: 1.5rem 2rem;
  margin-bottom: 1.5rem;
  display: flex;
  align-items: center;
  gap: 1.2rem;
  box-shadow: var(--shadow);
  animation: fadeSlideIn 0.6s ease;
}
.studybuddy-header h1 {
  font-family: 'Outfit', sans-serif;
  font-size: 2rem;
  font-weight: 700;
  color: white !important;
  margin: 0;
  text-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.studybuddy-header p {
  color: rgba(255,255,255,0.85) !important;
  font-size: 0.95rem;
  margin: 0.2rem 0 0;
}

/* ── Chat bubbles ───────────────────────────────────────────────── */
.chat-container {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  padding-bottom: 1rem;
}

.msg-row {
  display: flex;
  align-items: flex-start;
  gap: 0.75rem;
  animation: fadeSlideIn 0.3s ease;
}
.msg-row.user  { flex-direction: row-reverse; }
.msg-row.bot   { flex-direction: row; }

.avatar {
  width: 40px;
  height: 40px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.2rem;
  flex-shrink: 0;
  box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}
.avatar.bot  { background: linear-gradient(135deg, #6C63FF, #00D4AA); }
.avatar.user { background: linear-gradient(135deg, #FF6B6B, #FF9A3C); }

.bubble {
  max-width: 75%;
  padding: 0.9rem 1.2rem;
  border-radius: var(--radius);
  line-height: 1.6;
  font-size: 0.95rem;
  box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.bubble.bot {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-top-left-radius: 4px;
  color: var(--text-main);
}
.bubble.user {
  background: linear-gradient(135deg, #6C63FF, #5a52d5);
  border-top-right-radius: 4px;
  color: white;
}
.bubble strong { color: #00D4AA !important; }
.bubble.user strong { color: #FFE082 !important; }

/* ── Metric cards ───────────────────────────────────────────────── */
.metric-card {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 1rem;
  text-align: center;
  transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 24px rgba(108,99,255,0.25);
}
.metric-value {
  font-family: 'Outfit', sans-serif;
  font-size: 1.8rem;
  font-weight: 700;
  color: var(--primary);
}
.metric-label {
  font-size: 0.8rem;
  color: var(--text-sub);
  margin-top: 0.3rem;
}

/* ── Risk badge ─────────────────────────────────────────────────── */
.risk-badge {
  display: inline-block;
  padding: 0.35rem 0.9rem;
  border-radius: 20px;
  font-weight: 600;
  font-size: 0.85rem;
}
.risk-high { background: rgba(255,107,107,0.2); color: #FF6B6B; border: 1px solid #FF6B6B; }
.risk-low  { background: rgba(0,212,170,0.2);   color: #00D4AA; border: 1px solid #00D4AA; }

/* ── Input area ─────────────────────────────────────────────────── */
.stTextInput > div > div {
  background: var(--bg-card2) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-main) !important;
  font-size: 0.95rem !important;
}
.stTextInput > div > div:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 0 0 0 3px rgba(108,99,255,0.2) !important;
}
.stTextInput input { color: var(--text-main) !important; }

/* ── Buttons ────────────────────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(135deg, var(--primary), var(--primary-d)) !important;
  color: white !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  padding: 0.55rem 1.2rem !important;
  transition: all 0.2s !important;
  box-shadow: 0 4px 14px rgba(108,99,255,0.35) !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 24px rgba(108,99,255,0.5) !important;
}

/* ── Dividers, labels ───────────────────────────────────────────── */
hr { border-color: var(--border) !important; }
.stMarkdown h3 { color: var(--primary) !important; }
label, .stSelectbox label { color: var(--text-sub) !important; font-size: 0.85rem !important; }

/* ── Progress bar ───────────────────────────────────────────────── */
.stProgress > div > div > div { background: linear-gradient(90deg, #6C63FF, #00D4AA) !important; }

/* ── Animations ─────────────────────────────────────────────────── */
@keyframes fadeSlideIn {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50%       { opacity: 0.4; }
}
.typing-dot {
  display: inline-block;
  width: 8px; height: 8px;
  background: var(--primary);
  border-radius: 50%;
  animation: pulse 1.2s infinite;
  margin: 0 2px;
}
.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }

/* ── Session card ───────────────────────────────────────────────── */
.session-card {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.8rem 1rem;
  margin-bottom: 0.5rem;
  cursor: pointer;
  transition: border-color 0.2s;
}
.session-card:hover { border-color: var(--primary); }
</style>
""", unsafe_allow_html=True)


# ── Session state helpers ──────────────────────────────────────────
def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent    = None
        st.session_state.messages = []       # [{"role": "bot"|"user", "content": str}]
        st.session_state.session_id = None
        st.session_state.loading  = False


def get_agent() -> StudyBuddyAgent:
    if st.session_state.agent is None:
        st.session_state.agent = StudyBuddyAgent(
            session_id=st.session_state.get("session_id")
        )
    return st.session_state.agent


def add_message(role: str, content: str):
    st.session_state.messages.append({"role": role, "content": content})


# ── Render a single chat message ───────────────────────────────────
def render_message(role: str, content: str):
    icon  = "📚" if role == "bot" else "🎓"
    cls   = "bot" if role == "bot" else "user"
    st.markdown(
        f"""
        <div class="msg-row {cls}">
          <div class="avatar {cls}">{icon}</div>
          <div class="bubble {cls}">{content.replace(chr(10), '<br>')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ────────────────────────────────────────────────────────
def render_sidebar(agent: StudyBuddyAgent):
    st.sidebar.markdown("### 📊 Session Info")
    st.sidebar.markdown("---")

    # Student info
    name = agent.session.name
    st.sidebar.markdown(f"**Student:** {name}")
    st.sidebar.markdown(f"**Session ID:** `{agent.session.session_id}`")

    # Risk assessment
    pred = agent.session.data.get("prediction", {})
    if pred:
        label = pred.get("risk_label", "—")
        score = pred.get("risk_score", 0)
        badge_cls = "risk-high" if pred.get("at_risk") else "risk-low"
        st.sidebar.markdown(f"**Risk Status:**")
        st.sidebar.markdown(
            f'<span class="risk-badge {badge_cls}">{label}</span> ({score:.0%})',
            unsafe_allow_html=True
        )
        st.sidebar.markdown("")

        # Progress bar
        st.sidebar.markdown("**Risk Score:**")
        st.sidebar.progress(score)

    # Signals
    signals = pred.get("weak_signals", [])
    if signals:
        st.sidebar.markdown("**Key Risk Signals:**")
        for s in signals:
            st.sidebar.markdown(f"• {s}")

    st.sidebar.markdown("---")

    # Study plan
    plan = agent.session.data.get("study_plan", "")
    if plan:
        with st.sidebar.expander("📚 Study Plan", expanded=False):
            st.markdown(plan)

    # Progress
    confidence = agent.session.data.get("self_confidence", [])
    if confidence:
        st.sidebar.markdown("**Confidence History:**")
        scores = [c["score"] for c in confidence]
        for i, s in enumerate(scores):
            stars = "⭐" * s + "☆" * (5 - s)
            st.sidebar.markdown(f"Session {i+1}: {stars}")

    st.sidebar.markdown("---")

    # Quick commands
    st.sidebar.markdown("### ⚡ Quick Actions")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("📚 Study Plan", key="sb_plan"):
        st.session_state._queued_msg = "plan"
    if col2.button("🎯 Practice", key="sb_practice"):
        st.session_state._queued_msg = "practice"
    if st.sidebar.button("📈 Progress", key="sb_progress"):
        st.session_state._queued_msg = "progress"
    if st.sidebar.button("🔄 New Session", key="sb_new"):
        st.session_state.clear()
        st.rerun()

    st.sidebar.markdown("---")

    # Intake data viewer
    intake = agent.session.data.get("intake", {})
    if intake:
        with st.sidebar.expander("🗂️ Your Profile", expanded=False):
            display = {
                "Age": intake.get("age", "—"),
                "Study Time": ["","<2h/wk","2-5h/wk","5-10h/wk",">10h/wk"][intake.get("studytime", 0)] if isinstance(intake.get("studytime"), int) else "—",
                "Past Failures": intake.get("failures", "—"),
                "Absences": intake.get("absences", "—"),
                "Grade G1": f"{intake.get('G1', '—')}/20",
                "Grade G2": f"{intake.get('G2', '—')}/20",
                "Subject": intake.get("subject_name", "—"),
                "Internet": "✅" if intake.get("internet") else "❌",
                "Higher Ed": "✅" if intake.get("higher") else "❌",
            }
            for k, v in display.items():
                st.markdown(f"**{k}:** {v}")

    # IBM branding
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small>🔵 IBM SkillsBuild AI Agent<br>"
        "SDG 4: Quality Education<br>"
        "Powered by watsonx.ai Granite</small>",
        unsafe_allow_html=True
    )


# ── Main UI ────────────────────────────────────────────────────────
def main():
    init_state()

    # ── Header ────────────────────────────────────────────────────
    st.markdown("""
    <div class="studybuddy-header">
      <div style="font-size:3rem;">📚</div>
      <div>
        <h1>StudyBuddy</h1>
        <p>AI Personalized Tutoring Agent · IBM SkillsBuild · SDG 4: Quality Education</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────
    tab_chat, tab_metrics, tab_about = st.tabs(["💬 Chat", "📊 Metrics & Results", "ℹ️ About"])

    with tab_chat:
        _render_chat_tab()

    with tab_metrics:
        _render_metrics_tab()

    with tab_about:
        _render_about_tab()


def _render_chat_tab():
    agent = get_agent()

    # Render sidebar
    render_sidebar(agent)

    # Initialize chat with welcome message
    if not st.session_state.messages:
        welcome = agent.get_welcome()
        add_message("bot", welcome)

    # Check for queued sidebar commands
    queued = st.session_state.pop("_queued_msg", None)
    if queued:
        add_message("user", queued)
        with st.spinner(""):
            resp = agent.chat(queued)
        add_message("bot", resp)

    # ── Chat display area ─────────────────────────────────────────
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        render_message(msg["role"], msg["content"])
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Input area ────────────────────────────────────────────────
    st.markdown("---")
    col_input, col_send = st.columns([6, 1])

    with col_input:
        user_input = st.text_input(
            label="Message",
            placeholder="Type your message here… (e.g. 'practice', 'plan', or ask anything!)",
            key="chat_input",
            label_visibility="collapsed",
        )
    with col_send:
        send_clicked = st.button("Send ➤", key="send_btn", use_container_width=True)

    if send_clicked and user_input.strip():
        # Add user message
        add_message("user", user_input.strip())

        # Show typing indicator via spinner
        with st.spinner("StudyBuddy is thinking…"):
            time.sleep(0.3)   # brief pause for UX
            response = agent.chat(user_input.strip())

        add_message("bot", response)
        st.rerun()

    # Keyboard shortcut hint
    st.markdown(
        "<small style='color:#9196B0;'>💡 Tip: Type **'practice'** for questions, "
        "**'plan'** for your study plan, **'progress'** to track improvement, "
        "or **'help'** for all commands.</small>",
        unsafe_allow_html=True
    )


def _render_metrics_tab():
    st.markdown("### 📊 Model Performance & Evaluation")

    # Load evaluation report if available
    report_path = ROOT / "model" / "evaluation_report.json"

    if not report_path.exists():
        st.info("🔄 Model not trained yet. Run `python model/train.py` to generate metrics.")
        st.markdown("""
        ```bash
        cd StudyBuddy
        python data/preprocess.py
        python model/train.py
        ```
        """)
        return

    with open(report_path) as f:
        report = json.load(f)

    models_data = report.get("models", [])
    primary     = next((m for m in models_data if "Extra Trees" in m["name"]), {})

    # ── Top-line metrics ─────────────────────────────────────────
    st.markdown("#### 🏆 Primary Model: Extra Trees Classifier")
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        ("Accuracy",  primary.get("accuracy", 0)),
        ("Precision", primary.get("precision", 0)),
        ("Recall",    primary.get("recall", 0)),
        ("F1-Score",  primary.get("f1_score", 0)),
        ("ROC-AUC",   primary.get("roc_auc", 0)),
    ]
    for col, (label, val) in zip([c1,c2,c3,c4,c5], metrics):
        col.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{val:.1%}</div>'
            f'<div class="metric-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("")

    # Cross-validation
    st.markdown(
        f"**Cross-Validation (5-fold) F1:** "
        f"{primary.get('cv_f1_mean', 0):.1%} ± {primary.get('cv_f1_std', 0):.1%}"
    )

    st.markdown("---")

    # ── Baseline comparison ───────────────────────────────────────
    st.markdown("#### 📈 Model Comparison")
    import pandas as pd
    rows = []
    for m in models_data:
        rows.append({
            "Model":      m["name"],
            "Accuracy":   f"{m['accuracy']:.1%}",
            "Precision":  f"{m['precision']:.1%}",
            "Recall":     f"{m['recall']:.1%}",
            "F1-Score":   f"{m['f1_score']:.1%}",
            "ROC-AUC":    f"{m['roc_auc']:.1%}",
            "CV F1 Mean": f"{m['cv_f1_mean']:.1%}",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Confusion matrix ──────────────────────────────────────────
    st.markdown("#### 🔲 Confusion Matrix")
    cm_path = ROOT / "model" / "confusion_matrix.png"
    roc_path = ROOT / "model" / "roc_curve.png"
    fi_path  = ROOT / "model" / "feature_importance.png"

    col_a, col_b = st.columns(2)
    if cm_path.exists():
        col_a.image(str(cm_path), caption="Confusion Matrix — Extra Trees Classifier")
    if roc_path.exists():
        col_b.image(str(roc_path), caption="ROC Curve — Extra Trees Classifier")

    if fi_path.exists():
        st.markdown("#### 🔑 Feature Importance (Top 15)")
        st.image(str(fi_path), caption="Feature Importance — Extra Trees Classifier")

    # Dataset info
    st.markdown("---")
    st.markdown("#### 📁 Dataset Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Training Samples", report.get("train_samples", "—"))
    col2.metric("Test Samples",     report.get("test_samples", "—"))
    col3.metric("Features",         report.get("feature_count", "—"))


def _render_about_tab():
    st.markdown("""
    ## 📚 About StudyBuddy

    **StudyBuddy** is an AI-powered personalized tutoring agent developed for the
    **IBM SkillsBuild AI Automation Internship**, addressing **SDG 4: Quality Education**.

    ---

    ### 🎯 What It Does

    | Feature | Description |
    |---------|-------------|
    | 🔍 **Risk Assessment** | Uses a trained Extra Trees ML model to identify if a student is at risk of falling behind |
    | 📚 **Personalized Study Plans** | Generates a targeted 3-action weekly plan based on the student's specific weak areas |
    | 💡 **Socratic Tutoring** | Gives hints first, not answers — encourages active learning |
    | 📈 **Progress Tracking** | Tracks confidence self-ratings across sessions to show improvement |
    | 🔒 **Guardrails** | Refuses to do homework directly; redirects off-topic queries politely |

    ---

    ### 🏗️ Architecture

    ```
    User (Streamlit UI)
         │
         ▼
    StudyBuddy Agent (agent/agent.py)
         │
         ├─► watsonx.ai Granite LLM  ←── Study plans, hints, explanations
         │
         ├─► FastAPI /predict         ←── ML risk assessment tool
         │        │
         │        └─► Extra Trees Classifier (scikit-learn)
         │                   │
         │                   └─► UCI Student Performance Dataset
         │
         └─► SessionStore (disk-backed) ←── Conversation memory & progress
    ```

    ---

    ### 🛠️ Tech Stack

    | Component | Technology |
    |-----------|-----------|
    | ML Model | scikit-learn ExtraTreesClassifier |
    | API | FastAPI + Uvicorn |
    | UI | Streamlit |
    | LLM | IBM watsonx.ai Granite-13B |
    | Dataset | UCI Student Performance (Math) |
    | Storage | Local JSON (disk-backed sessions) |

    ---

    ### 🌍 SDG 4: Quality Education

    > *"Ensure inclusive and equitable quality education and promote lifelong learning opportunities for all."*

    StudyBuddy directly addresses **Target 4.1** (ensure all students complete quality secondary education)
    by providing early identification of at-risk students and personalized intervention through AI tutoring.

    ---

    ### ⚙️ How to Run

    ```bash
    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. Copy and fill in credentials
    cp .env.example .env

    # 3. Preprocess data + train model
    python data/preprocess.py
    python model/train.py

    # 4. Start the prediction API
    uvicorn api.main:app --host 0.0.0.0 --port 8000 &

    # 5. Launch the UI
    streamlit run ui/app.py
    ```

    ---

    ### 👨‍💻 Project Details

    - **Platform**: IBM SkillsBuild AI Automation Internship
    - **SDG**: Goal 4 — Quality Education
    - **Dataset**: UCI ML Repository – Student Performance (CC BY 4.0)
    - **IBM Tools**: watsonx.ai Granite, IBM Cloud (for deployment)
    """)


if __name__ == "__main__":
    main()
