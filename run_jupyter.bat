@echo off
echo Starting Jupyter with Heart Disease environment...
cd "d:\Heart disease"
call .venv\Scripts\activate.bat
echo Environment activated. Starting Jupyter...
jupyter notebook
pause