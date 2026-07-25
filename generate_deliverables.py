from pptx import Presentation

def replace_text(shape, new_text):
    if shape.has_text_frame:
        # Clear all paragraphs except the first one
        text_frame = shape.text_frame
        p = text_frame.paragraphs[0]
        # Keep the formatting of the first run if it exists
        if p.runs:
            font = p.runs[0].font
            p.runs[0].text = new_text
            # Remove subsequent runs
            for i in range(len(p.runs) - 1, 0, -1):
                p._element.remove(p.runs[i]._r)
        else:
            p.text = new_text
        
        # Remove subsequent paragraphs
        for i in range(len(text_frame.paragraphs) - 1, 0, -1):
            p = text_frame.paragraphs[i]
            p._element.getparent().remove(p._element)

def process_project_ppt():
    prs = Presentation(r'd:\IBM_BharatCares\SAMPLE PROJECT_PPT_CodeCrafters.pptx')
    
    # Slide 1
    replace_text(prs.slides[0].shapes[0], "StudyBuddy - AI Personalized Tutoring Agent")
    replace_text(prs.slides[0].shapes[1], "Full Name : [Your Name]\nRegistered Mail ID : [Your Mail ID]\nCollege Name : [Your College]\nMob No. : [Your Number]\nIBM SkillsBuild platform mail ID : [Your IBM Mail ID]")
    
    # Slide 2
    replace_text(prs.slides[1].shapes[2], "StudyBuddy Overview:\nAn AI-powered tutoring agent that diagnoses academic risk and plans personalized study sessions.\n\nTraditional education struggles with early identification of struggling students and relies on expensive private tutors.")
    
    # Slide 3
    replace_text(prs.slides[2].shapes[2], "Objective:\nDevelop a machine learning model to predict academic risk based on demographics/health/grades, and deploy an AI tutor to mitigate that risk.\n\nSpecific Goals:\n1. Train Extra Trees classifier on student data.\n2. Implement Socratic AI agent using watsonx.ai.\n3. Deploy FastAPI backend and Streamlit UI.")
    
    # Slide 4
    replace_text(prs.slides[3].shapes[3], "Goal Chosen: SDG 4 (Quality Education) - Target 4.1\nProblem Statement:\nStudents falling behind go unnoticed until they fail. Private tutoring is expensive, creating socioeconomic barriers.")
    replace_text(prs.slides[3].shapes[4], "Rationale:\nPromotes equitable access to 24/7 personalized tutoring, breaking down socioeconomic educational barriers and improving pass rates.")
    
    # Slide 5
    replace_text(prs.slides[4].shapes[3], "Data Collection:\nUCI Student Performance Dataset (395 samples, 48 features).\n\nPreprocessing:\nData cleaning, handling missing values, standard scaling for model suitability.")
    replace_text(prs.slides[4].shapes[5], "Feature Selection:\nKey demographic, social, and academic features (e.g., absences, previous failures, study time).\n\nFeature Engineering:\nStandardized features for robust Extra Trees training.")
    
    # Slide 6
    replace_text(prs.slides[5].shapes[2], "Algorithm Used:\nExtra Trees Classifier:\nChosen for its high performance and robustness against overfitting on structured datasets.\n\nModel Training:\nConfigured for max_depth: None, min_samples_split: 2, n_estimators: 200.")
    
    # Slide 7
    replace_text(prs.slides[6].shapes[2], "Metrics Used:\nAccuracy: 87.34% (Proportion of true results)\nROC-AUC: 0.9217\nPrecision: 0.8421\nRecall: 0.7619\nF1 Score: 0.8000")
    
    # Slide 8
    replace_text(prs.slides[7].shapes[2], "IBM Cloud and Watsonx.ai:\nUsed Watsonx Granite models for the AI Socratic tutor.\n\nscikit-learn:\nUsed for training the Extra Trees risk prediction model.\n\nFastAPI & Streamlit:\nBackend and frontend frameworks for deployment.")
    
    # Slide 9
    replace_text(prs.slides[8].shapes[1], "Early Detection:\nEnables early identification of at-risk students, crucial for preventing academic failure.\n\nEquitable Tutoring:\nProvides a 24/7 personalized AI tutor using the Socratic method.")
    
    # Slide 10
    replace_text(prs.slides[9].shapes[2], "Proprietary Integration:\nIntegration of IBM Watsonx.ai Granite models with a custom Extra Trees predictive model.\n\nEthical Guardrails:\nStrict rules against completing homework directly; enforces the Socratic method and encouraging tone.")
    
    # Slide 11
    replace_text(prs.slides[10].shapes[3], "Here is the confusion matrix and performance metrics for the Extra Trees Classifier model (Accuracy: 87.3%).")
    
    # Slide 12
    replace_text(prs.slides[11].shapes[2], "Deployed Model allows students to interact directly through a Streamlit UI for personalized AI tutoring and study planning.")
    
    # Slide 13
    replace_text(prs.slides[12].shapes[2], "The model successfully predicts 'at-risk' or 'low-risk' based on student features, and the AI agent generates a customized weekly study plan.")
    
    # Slide 14
    replace_text(prs.slides[13].shapes[2], "Direct Link:\n[Insert Streamlit Cloud / IBM Code Engine URL Here]\n\nGitHub Repository:\n[Insert GitHub Link]")
    
    # Slide 15
    replace_text(prs.slides[14].shapes[2], "Summary:\nDeveloped an end-to-end AI platform (StudyBuddy) for student risk prediction and equitable Socratic tutoring using IBM watsonx.ai and scikit-learn.")
    
    prs.save(r'd:\IBM_BharatCares\StudyBuddy_Project.pptx')
    print("Saved StudyBuddy_Project.pptx")

def process_lean_canvas():
    prs = Presentation(r'd:\IBM_BharatCares\lean-canvas-converted.pptx')
    slide = prs.slides[0]
    
    # Mapping based on shape inspection
    # Shape 0: Top 3 problems
    replace_text(slide.shapes[0], "Problem:\n- Students falling behind unnoticed.\n- Private tutoring is expensive.\n- Socioeconomic educational barriers.")
    # Shape 1: Top 3 features
    replace_text(slide.shapes[1], "Solution:\n- ML classifier for academic risk.\n- Conversational AI (watsonx.ai).\n- Personalized study plans.")
    # Shape 2: Single, clear and compelling message
    replace_text(slide.shapes[2], "Unique Value Proposition:\nA 24/7 personalized AI tutor using the Socratic method, paired with a predictive ML model to flag academic risk early.")
    # Shape 3: Can't be easily copied
    replace_text(slide.shapes[3], "Unfair Advantage:\nProprietary integration of IBM Watsonx.ai Granite with a custom Extra Trees predictive model; strict ethical guardrails.")
    # Shape 4: Target Customers
    replace_text(slide.shapes[4], "Customer Segments:\n- Secondary/early college students.\n- Parents.\n- Educational institutions.")
    # Shape 5: Existing Alternatives
    replace_text(slide.shapes[5], "Existing Alternatives:\n- Expensive private tutors.\n- Generic online videos.")
    # Shape 6: Key activities
    replace_text(slide.shapes[6], "Key Metrics:\n- Model Accuracy (87.3%).\n- Student engagement duration.\n- Reduction in 'at-risk' status.")
    # Shape 7: X for Y analogy
    replace_text(slide.shapes[7], "High-Level Concept:\nAn AI-powered academic safety net and personal tutor for every student.")
    # Shape 8: Path to customers
    replace_text(slide.shapes[8], "Channels:\n- School partnerships.\n- Ed-tech blogs.\n- Direct-to-student web app.")
    # Shape 9: Ideal customers
    replace_text(slide.shapes[9], "Early Adopters:\nSchools looking to improve pass rates, students struggling with specific subjects.")
    # Shape 10: Costs
    replace_text(slide.shapes[10], "Cost Structure:\n- IBM Cloud inference (watsonx.ai).\n- Server hosting (Code Engine).\n- Maintenance.")
    # Shape 11: Revenue
    replace_text(slide.shapes[11], "Revenue Streams:\n- B2B licensing to schools.\n- Freemium B2C model (basic prediction free, tutoring subscription).")
    # Shape 12: Startup Name
    replace_text(slide.shapes[12], "StudyBuddy")
    
    prs.save(r'd:\IBM_BharatCares\StudyBuddy_Lean_Canvas.pptx')
    print("Saved StudyBuddy_Lean_Canvas.pptx")

if __name__ == "__main__":
    process_project_ppt()
    process_lean_canvas()
