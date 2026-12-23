@echo off
cd /d "%~dp0"
call C:\ProgramData\miniconda3\Scripts\activate.bat kaggle-env
python main.py
pause