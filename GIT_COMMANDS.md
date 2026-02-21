# 🗂️ GIT SETUP & COMMIT GUIDE
# Sentiment Analysis API — GATE 2027 Project
# Run these commands in Command Prompt (Windows) or Terminal (Mac/Linux)
# ============================================================


# ═══════════════════════════════════════════════════════════
# STEP 1 — ONE-TIME SETUP (do this only once ever)
# ═══════════════════════════════════════════════════════════

# Set your name and email (shows up in commits)
git config --global user.name "Your Name"
git config --global user.email "your@email.com"

# Verify settings saved correctly
git config --global --list


# ═══════════════════════════════════════════════════════════
# STEP 2 — CREATE REPO ON GITHUB (do this once)
# ═══════════════════════════════════════════════════════════

# 1. Go to https://github.com → Click "New Repository"
# 2. Name it: sentiment-analysis-api
# 3. Set to Public
# 4. DO NOT add README or .gitignore (we already have them)
# 5. Click "Create Repository"
# 6. Copy the HTTPS URL shown — looks like:
#    https://github.com/YOUR_USERNAME/sentiment-analysis-api.git


# ═══════════════════════════════════════════════════════════
# STEP 3 — INITIALIZE YOUR LOCAL PROJECT (do this once)
# ═══════════════════════════════════════════════════════════

# Navigate into your project folder
cd path\to\sentiment-analysis-api          # Windows example
# cd ~/projects/sentiment-analysis-api     # Mac/Linux example

# Initialize git in this folder
git init

# Connect your local folder to GitHub
git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis-api.git

# Verify remote is set
git remote -v


# ═══════════════════════════════════════════════════════════
# STEP 4 — FIRST COMMIT (push everything up)
# ═══════════════════════════════════════════════════════════

# Check what files git sees
git status

# Stage ALL files for commit
git add .

# Commit with a message
git commit -m "Initial project structure — data, models, API, tests"

# Push to GitHub (first time sets upstream)
git push -u origin main

# If your default branch is "master" instead of "main":
# git push -u origin master


# ═══════════════════════════════════════════════════════════
# STEP 5 — EVERYDAY WORKFLOW (repeat whenever you code)
# ═══════════════════════════════════════════════════════════

# 1. CHECK — see what changed
git status

# 2. STAGE — pick files to commit
git add src/data/preprocessing.py          # add one file
git add src/                               # add entire folder
git add .                                  # add everything

# 3. COMMIT — save a snapshot with a message
git commit -m "Add TextPreprocessor class with URL and HTML cleaning"

# 4. PUSH — upload to GitHub
git push


# ═══════════════════════════════════════════════════════════
# GOOD COMMIT MESSAGE EXAMPLES (for this project)
# ═══════════════════════════════════════════════════════════

git commit -m "feat: add data loader with IMDB support and train/val/test split"
git commit -m "feat: implement baseline TF-IDF + Logistic Regression model"
git commit -m "feat: add DistilBERT fine-tuning pipeline"
git commit -m "feat: create FastAPI endpoints for /predict and /batch"
git commit -m "feat: add Redis caching to prediction service"
git commit -m "test: add API and preprocessing unit tests"
git commit -m "fix: handle empty text edge case in batch endpoint"
git commit -m "docs: update README with deployment instructions"
git commit -m "docker: add Dockerfile and docker-compose with Redis"


# ═══════════════════════════════════════════════════════════
# USEFUL COMMANDS (handy to know)
# ═══════════════════════════════════════════════════════════

# See commit history (log)
git log --oneline

# See what changed in a file before staging
git diff src/api/main.py

# Unstage a file (if you added it by mistake)
git restore --staged src/models/bert_model.py

# Undo changes to a file (go back to last commit — WARNING: loses changes)
git restore src/api/main.py

# Create a new branch for a feature
git checkout -b feature/add-redis-cache

# Switch back to main
git checkout main

# Pull latest from GitHub (if working on multiple machines)
git pull


# ═══════════════════════════════════════════════════════════
# WEEK-BY-WEEK COMMIT PLAN FOR THIS PROJECT
# ═══════════════════════════════════════════════════════════

# Day 1-2: Setup
git commit -m "chore: initial project setup with folder structure and requirements"
git commit -m "feat: add TextPreprocessor and DataLoader classes"

# Day 3-5: Baseline
git commit -m "feat: implement BaselineModel (TF-IDF + Logistic Regression)"
git commit -m "feat: add train.py script with CLI arguments"

# Day 6-7: BERT
git commit -m "feat: implement SentimentBERT with DistilBERT fine-tuning"
git commit -m "feat: add model evaluation and metrics logging"

# Day 8-10: API
git commit -m "feat: create FastAPI app with /predict /batch /health endpoints"
git commit -m "feat: add Pydantic request/response models with validation"
git commit -m "feat: add Redis caching in PredictionService"

# Day 11-14: Tests
git commit -m "test: add unit tests for API endpoints with mocks"
git commit -m "test: add preprocessing unit tests"

# Day 15-17: Docker
git commit -m "docker: add Dockerfile and docker-compose with Redis service"

# Day 18-19: Deploy
git commit -m "ci: add deployment notes and AWS EC2 setup guide"

# Day 20-21: Polish
git commit -m "docs: complete README with badges, examples, and architecture"
