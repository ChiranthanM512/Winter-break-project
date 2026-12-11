<<<<<<< HEAD
# Campus Placement Data Analytics, Student Search, and Placement Prediction System

End-to-end Python web application combining **PostgreSQL / Supabase DBMS** (`pg_trgm` fuzzy search & role-based access), **Scikit-learn ML** (leakage-free placement prediction), and **LangGraph + Hugging Face** (`Qwen/Qwen2.5-Coder-32B-Instruct` with local deterministic fallbacks) in a 5-tab **Streamlit** dashboard.

---

## Project Structure

- `app.py` — 5-tab Streamlit web application (**Upload Data**, **Student Search**, **SQL Factor Analytics**, **Placement Prediction (ML)**, **AI Analyst**)
- `schema.sql` — PostgreSQL schema (`students`, `student_skills`, `placements`, `upload_logs`), `pg_trgm` GIN indexes, and `app_readonly` role
- `db.py` — SQLAlchemy `writer_engine` & `readonly_engine`, atomic `ON CONFLICT (reg_no) DO UPDATE` upserts, and automatic local SQLite fallback when `.env` is unconfigured
- `ingestion_agent.py` — LangGraph `StateGraph` pipeline with local PII masking, Hugging Face header mapping + local fallback, Kaggle normalization, and 3-retry validation loop
- `search_service.py` — Direct parameterized SQL search (`ILIKE` + `pg_trgm` `similarity()`) with ReportLab PDF and CSV profile exports
- `analytics_service.py` — Read-only SQL factor queries (Branch, CGPA, Internships, Skills) and guarded NL-to-SQL AI Analyst
- `ml_model.py` — Leakage-free `ColumnTransformer` + `RandomForestClassifier` pipeline (80/20 stratified split)
- `scheduler.py` — `APScheduler` daily background job scanning `incoming_uploads/` and archiving processed files to `archive/`
- `requirements.txt` & `.env.example` — Dependencies and environment variable template

---

## Prerequisites

1. **Dataset:** Copy `Placement_Data_Full_Class.csv` (Kaggle Campus Recruitment Dataset) into the project root folder:
   ```text
   c:\Users\chira\Downloads\winter_mini_project\Placement_Data_Full_Class.csv
   ```
2. **Database & LLM (Optional for Local Demo Mode):**
   - Without `.env`, the app runs in **Local SQLite Fallback Mode** with the local rule-based header/SQL fallback.
   - For full **PostgreSQL (Supabase)** + **Hugging Face Inference API** mode:
     1. Run `schema.sql` in your Supabase SQL Editor.
     2. Copy `.env.example` to `.env` and fill in `SUPABASE_WRITER_URL`, `SUPABASE_READONLY_URL`, and `HF_TOKEN`.

---

## Quick Start in VS Code Terminal (PowerShell)

Open the project folder in VS Code, open a new **PowerShell** terminal (`Ctrl + ~`), and run:

### 1. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, either run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or invoke Python directly via `.\.venv\Scripts\python.exe` without activating.

*(If setting up on a fresh machine without `.venv`, create and install first:)*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env` (Optional — for Supabase PostgreSQL & Hugging Face)

```powershell
Copy-Item .env.example .env
```
Edit `.env` with your `SUPABASE_WRITER_URL`, `SUPABASE_READONLY_URL`, and `HF_TOKEN`.

### 3. Train & Verify the ML Model

Make sure `Placement_Data_Full_Class.csv` is in the project root, then run:

```powershell
.\.venv\Scripts\python.exe ml_model.py
```

This prints the 80/20 stratified held-out **Test Accuracy**, **Precision**, **Recall**, **F1-Score**, **Confusion Matrix**, and top **Feature Importances**.

### 4. Launch the Streamlit Web Application

```powershell
streamlit run app.py
```

VS Code / Streamlit will print a local URL (typically `http://localhost:8501`). Open it in your browser, go to **Tab 1 (Upload Data)**, and click **Load Kaggle Baseline Dataset (`Placement_Data_Full_Class.csv`)** to populate the database.

### 5. (Optional) Run the Daily Folder Scheduler

In a separate VS Code terminal, start the `APScheduler` watcher to automatically ingest `.csv` / `.xlsx` files dropped into `incoming_uploads/` and archive them to `archive/`:

```powershell
.\.venv\Scripts\python.exe scheduler.py
```
