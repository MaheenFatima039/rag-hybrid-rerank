@echo off
REM Double-click to open this RAG project as an app in your browser.
REM Uses the conda environment named "rag" (change RAG_ENV below), or a local .venv if there is one.
cd /d "%~dp0"
if not defined RAG_ENV set RAG_ENV=rag
set HF_HUB_DISABLE_XET=1

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\anaconda3\Scripts\activate.bat" %RAG_ENV%
) else if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\miniconda3\Scripts\activate.bat" %RAG_ENV%
)

python -m streamlit --version >nul 2>&1
if errorlevel 1 (
    echo Streamlit is not installed in this environment.
    echo Run:  pip install -r requirements.txt
    pause
    exit /b 1
)
echo Starting the app... it will open in your browser. Close this window to stop it.
python -m streamlit run app.py
pause
