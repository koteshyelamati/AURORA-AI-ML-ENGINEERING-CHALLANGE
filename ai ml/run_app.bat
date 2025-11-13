@echo off
echo ============================================
echo   🚀 Starting Member Q&A Flask Application
echo ============================================

:: Step 1: Create virtual environment if not exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

:: Step 2: Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

:: Step 3: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Step 4: Install dependencies
if exist requirements.txt (
    echo Installing dependencies from requirements.txt...
    pip install -r requirements.txt
) else (
    echo No requirements.txt found, installing Flask and requests...
    pip install Flask requests
)

:: Step 5: Launch Flask app
echo Starting Flask server...
python app.py

:: Step 6: Keep window open after exit
pause
