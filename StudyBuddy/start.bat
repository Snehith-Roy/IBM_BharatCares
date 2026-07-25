@echo off
title StudyBuddy - AI Tutoring Agent
color 0A

echo.
echo  ========================================================
echo   StudyBuddy - IBM SkillsBuild AI Agent
echo   SDG 4: Quality Education
echo  ========================================================
echo.

:: Set Python Scripts on PATH
set PATH=%PATH%;C:\Users\Sathvik\AppData\Roaming\Python\Python313\Scripts

:: Change to project directory
cd /d "d:\IBM_BharatCares\StudyBuddy"

:: Kill any existing instances on those ports
echo  [1/3] Cleaning up old processes...
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8000" ^| find "LISTENING" 2^>nul') do taskkill /F /PID %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8501" ^| find "LISTENING" 2^>nul') do taskkill /F /PID %%a >nul 2>&1
timeout /t 1 /nobreak >nul

:: Start FastAPI in a new window
echo  [2/3] Starting Prediction API on port 8000...
start "StudyBuddy API" cmd /k "cd /d d:\IBM_BharatCares\StudyBuddy && python -m uvicorn api.main:app --host 0.0.0.0 --port 8000"
timeout /t 3 /nobreak >nul

:: Start Streamlit in a new window
echo  [3/3] Starting Streamlit UI on port 8501...
start "StudyBuddy UI" cmd /k "cd /d d:\IBM_BharatCares\StudyBuddy && streamlit run ui/app.py --server.port 8501"
timeout /t 4 /nobreak >nul

:: Open browser
echo.
echo  Opening browser...
start http://localhost:8501
start http://localhost:8000/docs

echo.
echo  ========================================================
echo   Both servers are running!
echo.
echo   StudyBuddy UI  ->  http://localhost:8501
echo   API Swagger    ->  http://localhost:8000/docs
echo  ========================================================
echo.
pause
