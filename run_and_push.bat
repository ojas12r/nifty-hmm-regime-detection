@echo off
REM ================================================================
REM  run_and_push.bat  —  Windows one-click: run model + push to GitHub
REM  EDIT LINE BELOW before running:
SET GITHUB_USER=ojas12r
REM ================================================================

SET REPO_NAME=nifty-hmm-regime-detection

echo.
echo ================================================================
echo  Nifty 50 HMM — Run and Push to GitHub
echo ================================================================
echo.

REM ── STEP 1: Create virtual environment ──────────────────────────
if not exist ".venv" (
    echo [1/5] Creating virtual environment...
    python -m venv .venv
) else (
    echo [1/5] Virtual environment already exists, skipping.
)

REM ── STEP 2: Activate ────────────────────────────────────────────
echo [2/5] Activating virtual environment...
call .venv\Scripts\activate.bat

REM ── STEP 3: Install dependencies ────────────────────────────────
echo [3/5] Installing dependencies...
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

REM ── STEP 4: Run the model ────────────────────────────────────────
echo [4/5] Training Gaussian HMM and generating analysis...
python gaussian_hmm_nifty.py
if %ERRORLEVEL% neq 0 (
    echo ERROR: Model failed to run. Check the error above.
    pause
    exit /b 1
)

echo.
echo Model training complete. Outputs saved to outputs\
echo.

REM ── STEP 5: Git init + commit + push ────────────────────────────
echo [5/5] Pushing to GitHub...

if not exist ".git" (
    git init
    git branch -M main
)

git add .
git commit -m "feat: Gaussian HMM market regime detection on Nifty 50 with profit benchmark"

git remote get-url origin >nul 2>&1
if %ERRORLEVEL% neq 0 (
    git remote add origin https://github.com/%GITHUB_USER%/%REPO_NAME%.git
)

git push -u origin main

echo.
echo ================================================================
echo  Done! Visit: https://github.com/%GITHUB_USER%/%REPO_NAME%
echo ================================================================
pause
