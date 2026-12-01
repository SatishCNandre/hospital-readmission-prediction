@echo off
python src\train.py
if errorlevel 1 exit /b 1
python src\visualize.py
if errorlevel 1 exit /b 1
streamlit run app.py
