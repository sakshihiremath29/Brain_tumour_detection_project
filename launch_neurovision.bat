@echo off
cd /d "%~dp0"

echo Starting NeuroVision AI...
call ".venv\Scripts\activate.bat"

start "" msedge --app=http://localhost:8501

streamlit run app.py --server.headless=true