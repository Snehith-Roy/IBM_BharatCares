# StudyBuddy — AI Personalized Tutoring Agent

> **IBM SkillsBuild AI Automation Internship**  
> **SDG 4: Quality Education**  
> Powered by **watsonx.ai Granite** · **scikit-learn** · **FastAPI** · **Streamlit**

---

## 🎯 What is StudyBuddy?

StudyBuddy is a conversational AI tutoring agent that:

1. **Diagnoses** student academic risk using a trained ML classifier
2. **Plans** a personalized weekly study plan based on identified weak areas
3. **Tutors** interactively using the Socratic method (hints first, not answers)
4. **Tracks** progress across multiple sessions

---

## 📁 Project Structure

```
StudyBuddy/
├── data/
│   ├── preprocess.py          # Download + clean UCI Student Performance dataset
│   └── student_clean.csv      # Generated after running preprocess.py
├── model/
│   ├── train.py               # Train Extra Trees + baselines + generate plots
│   ├── studybuddy_model.joblib  # Saved model (generated after training)
│   ├── scaler.joblib            # StandardScaler (generated after training)
│   ├── evaluation_report.json   # Metrics for slides (generated after training)
│   ├── confusion_matrix.png     # Slide 8 asset
│   ├── roc_curve.png            # Slide 8 asset
│   └── feature_importance.png   # Slide 6 asset
├── api/
│   └── main.py                # FastAPI prediction server (POST /predict)
├── agent/
│   ├── __init__.py
│   ├── agent.py               # Core conversational agent (watsonx.ai Granite)
│   ├── prompts.py             # All LLM prompt templates
│   └── session_store.py       # Disk-backed session manager
├── ui/
│   └── app.py                 # Streamlit chat UI
├── tests/
│   └── eval_harness.py        # 10-student automated evaluation
├── logs/
│   ├── sessions.json          # Conversation logs (auto-generated)
│   └── eval_results.json      # Evaluation report (generated after tests)
├── slides/                    # Place slide screenshots here
├── .env.example               # Credentials template
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Credentials

```bash
cp .env.example .env
# Edit .env and fill in your watsonx.ai API key and project ID
```

```env
WATSONX_API_KEY=your_ibm_cloud_api_key_here
WATSONX_PROJECT_ID=your_watsonx_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
API_BASE_URL=http://localhost:8000
```

> **Note:** The agent works in **fallback mode** without watsonx.ai credentials —
> it uses rule-based responses for study plans and hints. All other features (ML prediction, session memory, UI) work fully.

### 3. Preprocess Data & Train Model

```bash
# Download UCI dataset and clean it
python data/preprocess.py

# Train Extra Trees classifier + baselines + generate evaluation plots
python model/train.py
```

Expected output:
```
== StudyBuddy — Model Training ==
[train] Features: 48, Samples: 395, At-risk: 130 (32.9%)
[train] Best params: {'max_depth': None, 'min_samples_split': 2, 'n_estimators': 200}

── Extra Trees Classifier ──
   accuracy       : 0.8734
   precision      : 0.8421
   recall         : 0.7619
   f1_score       : 0.8000
   roc_auc        : 0.9217
   cv_f1_mean     : 0.7845

✅ Training complete!
```

### 4. Start the Prediction API

```bash
# In a separate terminal
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify: open http://localhost:8000/docs

### 5. Launch the UI

```bash
streamlit run ui/app.py
```

Open http://localhost:8501 in your browser.

---

## 🧪 Running Evaluations

```bash
python tests/eval_harness.py
```

Tests 10 synthetic student profiles across 5 criteria:
- ✅ Prediction API accuracy
- ✅ Study plan generation
- ✅ Homework guardrail compliance
- ✅ Hint-before-answer (Socratic) enforcement
- ✅ Session persistence

---

## 📊 Reproducing Slide Metrics

After training, find all slide-ready assets in `model/`:

| Asset | Slide |
|-------|-------|
| `confusion_matrix.png` | Slide 8 (Results) |
| `roc_curve.png` | Slide 8 (Results) |
| `feature_importance.png` | Slide 6 (Feature Selection) |
| `evaluation_report.json` | Reference for Accuracy/F1/ROC-AUC numbers |

---

## ☁️ IBM Cloud Deployment Guide

### Step 1: Deploy the ML Model on Watson Machine Learning

1. Log in to [IBM Cloud](https://cloud.ibm.com)
2. Open **Watson Studio** → New Project
3. Upload `model/studybuddy_model.joblib` to the project assets
4. Go to **Watson Machine Learning** → Deployments → New Deployment
5. Select **Online** deployment, choose the uploaded model
6. Copy the **Scoring Endpoint URL** and update `API_BASE_URL` in `.env`

### Step 2: Deploy the API on IBM Code Engine

```bash
# Build and push Docker image
docker build -t studybuddy-api ./api
docker tag studybuddy-api icr.io/<your-namespace>/studybuddy-api
docker push icr.io/<your-namespace>/studybuddy-api

# Deploy on Code Engine
ibmcloud ce application create \
  --name studybuddy-api \
  --image icr.io/<your-namespace>/studybuddy-api \
  --port 8000
```

### Step 3: Deploy the Streamlit UI

Option A — IBM Cloud Foundry:
```bash
# Push Streamlit app
ibmcloud cf push studybuddy-ui -m 512M --no-start
ibmcloud cf set-env studybuddy-ui API_BASE_URL <code-engine-url>
ibmcloud cf start studybuddy-ui
```

Option B — Free hosting (Streamlit Cloud):
1. Push this repo to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → select `ui/app.py`
4. Add secrets (WATSONX_API_KEY, etc.) in the Streamlit Cloud settings

---

## 📡 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Detailed model status |
| `/predict` | POST | Predict student risk |
| `/features` | GET | List expected input features |
| `/docs` | GET | Swagger UI |

### Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 17, "studytime": 2, "failures": 0, "absences": 4,
    "G1": 12, "G2": 13, "goout": 3, "Dalc": 1, "Walc": 2,
    "health": 4, "internet": true, "higher": true, "famsup": true
  }'
```

### Example Response

```json
{
  "at_risk": false,
  "risk_score": 0.2341,
  "risk_label": "Low Risk",
  "weak_signals": ["No critical risk factors identified — keep up the great work!"],
  "confidence": "High",
  "model_version": "1.0.0"
}
```

---

## 🛡️ Guardrails & Ethics

- **Homework refusal**: Agent never completes graded assignments directly
- **Socratic method**: Hints precede full answers (3-attempt rule)
- **Encouraging tone**: No shaming, always supportive language
- **Off-topic redirect**: Politely redirects non-educational queries
- **Age-appropriate**: Language calibrated for secondary/early college students

---

## 📜 Dataset License

UCI Student Performance Dataset  
Source: Paulo Cortez, University of Minho, Portugal  
License: **CC BY 4.0** — freely usable for academic and educational projects  
URL: https://archive.ics.uci.edu/dataset/320/student+performance

---

## 🌍 SDG 4: Quality Education

> *"Ensure inclusive and equitable quality education and promote lifelong learning opportunities for all"*

StudyBuddy addresses **Target 4.1** by:
- Early identification of at-risk students before they fall behind
- Personalized AI tutoring without socioeconomic barriers
- 24/7 availability regardless of access to private tutors
