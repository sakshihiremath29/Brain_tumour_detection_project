@echo off
cd /d "%~dp0"

echo Starting NeuroVision AI...
call ".venv\Scripts\activate.bat"

streamlit run app.py --server.headless=true