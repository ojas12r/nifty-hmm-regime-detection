#!/usr/bin/env bash
# ================================================================
#  run_and_push.sh  —  Linux/Mac one-click: run model + push to GitHub
#  EDIT LINE BELOW before running:
GITHUB_USER="your-username-here"
# ================================================================

REPO_NAME="nifty-hmm-regime-detection"
set -e

echo ""
echo "================================================================"
echo "  Nifty 50 HMM — Run and Push to GitHub"
echo "================================================================"
echo ""

# ── STEP 1: Virtual environment ───────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "[1/5] Creating virtual environment..."
    python3 -m venv .venv
else
    echo "[1/5] Virtual environment already exists, skipping."
fi

# ── STEP 2: Activate ─────────────────────────────────────────────
echo "[2/5] Activating virtual environment..."
source .venv/bin/activate

# ── STEP 3: Install dependencies ─────────────────────────────────
echo "[3/5] Installing dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

# ── STEP 4: Run the model ─────────────────────────────────────────
echo "[4/5] Training Gaussian HMM and generating analysis..."
python gaussian_hmm_nifty.py

echo ""
echo "Model training complete. Outputs saved to outputs/"
echo ""

# ── STEP 5: Git init + commit + push ─────────────────────────────
echo "[5/5] Pushing to GitHub..."

if [ ! -d ".git" ]; then
    git init
    git branch -M main
fi

git add .
git commit -m "feat: Gaussian HMM market regime detection on Nifty 50 with profit benchmark"

if ! git remote get-url origin &>/dev/null; then
    git remote add origin "https://github.com/${GITHUB_USER}/${REPO_NAME}.git"
fi

git push -u origin main

echo ""
echo "================================================================"
echo "  Done! Visit: https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo "================================================================"
