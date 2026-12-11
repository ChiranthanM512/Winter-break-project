"""Read-only SQL factor analytics and guarded Natural-Language AI Analyst."""

from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import pandas as pd
from sqlalchemy import text
import sqlparse

from db import ensure_schema_initialized, readonly_engine

load_dotenv()

HF_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"REPLACE|MERGE|CALL|EXEC|EXECUTE|COPY|VACUUM|ATTACH|PRAGMA|SET|LOCK)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = """
PostgreSQL Tables:
1. students(reg_no, student_name, branch, cgpa, tenth_pct, twelfth_pct, etest_pct, mba_pct, backlogs, internships_count, specialisation, updated_at)
2. student_skills(reg_no, skill_name)
3. placements(placement_id, reg_no, placement_status, company_name, job_role, salary_lpa, offer_date)
4. upload_logs(batch_id, filename, uploaded_at, rows_processed, rows_flagged, status)
Notes:
- placement_status values are 'Placed' or 'Unplaced'.
- salary_lpa is NULL when Unplaced.
- branch values include 'Computer Science', 'Commerce & Management', 'Other Streams', etc.
"""


def _branch_clause(branch_filter: str | None) -> tuple[str, dict[str, Any]]:
    if branch_filter and branch_filter != "All Branches":
        return "WHERE s.branch = :branch", {"branch": branch_filter}
    return "", {}


def get_available_branches() -> list[str]:
    """Return distinct branch names from the students table."""
    ensure_schema_initialized()
    sql = text("SELECT DISTINCT branch FROM students ORDER BY branch ASC")
    with readonly_engine.connect() as conn:
        df = pd.read_sql(sql, conn)
    return df["branch"].dropna().tolist()


def get_kpis(branch_filter: str | None = None) -> tuple[dict[str, Any], str]:
    """Fetch top-level placement KPIs using readonly_engine."""
    ensure_schema_initialized()
    where_sql, params = _branch_clause(branch_filter)
    raw_sql = f"""
SELECT
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS placement_rate_pct,
    ROUND(MAX(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS highest_ctc_lpa,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_ctc_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
{where_sql};
""".strip()
    with readonly_engine.connect() as conn:
        df = pd.read_sql(text(raw_sql.rstrip(";")), conn, params=params)
    row = df.iloc[0].to_dict() if not df.empty else {}
    return {
        "total_students": int(row.get("total_students") or 0),
        "placed_students": int(row.get("placed_students") or 0),
        "placement_rate_pct": float(row.get("placement_rate_pct") or 0.0),
        "highest_ctc_lpa": float(row.get("highest_ctc_lpa") or 0.0),
        "avg_ctc_lpa": float(row.get("avg_ctc_lpa") or 0.0),
    }, raw_sql


def get_branch_analytics(branch_filter: str | None = None) -> tuple[pd.DataFrame, str]:
    """Analyze placement rate and average salary across branches."""
    ensure_schema_initialized()
    where_sql, params = _branch_clause(branch_filter)
    raw_sql = f"""
SELECT
    s.branch,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_salary_lpa,
    ROUND(MAX(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS max_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
{where_sql}
GROUP BY s.branch
ORDER BY placement_rate_pct DESC, total_students DESC;
""".strip()
    with readonly_engine.connect() as conn:
        df = pd.read_sql(text(raw_sql.rstrip(";")), conn, params=params)
    return df, raw_sql


def get_cgpa_band_analytics(branch_filter: str | None = None) -> tuple[pd.DataFrame, str]:
    """Analyze how CGPA bands relate to placement rate and average salary."""
    ensure_schema_initialized()
    where_sql, params = _branch_clause(branch_filter)
    raw_sql = f"""
SELECT
    CASE
        WHEN s.cgpa IS NULL THEN 'Unknown'
        WHEN s.cgpa < 6.0 THEN '< 6.0'
        WHEN s.cgpa < 7.0 THEN '6.0 - 6.99'
        WHEN s.cgpa < 8.0 THEN '7.0 - 7.99'
        ELSE '8.0+'
    END AS cgpa_band,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
{where_sql}
GROUP BY cgpa_band
ORDER BY MIN(COALESCE(s.cgpa, 0)) ASC;
""".strip()
    with readonly_engine.connect() as conn:
        df = pd.read_sql(text(raw_sql.rstrip(";")), conn, params=params)
    return df, raw_sql


def get_internship_analytics(branch_filter: str | None = None) -> tuple[pd.DataFrame, str]:
    """Analyze how prior internships/work experience relate to placement rate and salary."""
    ensure_schema_initialized()
    where_sql, params = _branch_clause(branch_filter)
    raw_sql = f"""
SELECT
    CASE
        WHEN COALESCE(s.internships_count, 0) = 0 THEN '0 Internships'
        WHEN s.internships_count = 1 THEN '1 Internship'
        ELSE '2+ Internships'
    END AS internship_bucket,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
{where_sql}
GROUP BY internship_bucket
ORDER BY MIN(COALESCE(s.internships_count, 0)) ASC;
""".strip()
    with readonly_engine.connect() as conn:
        df = pd.read_sql(text(raw_sql.rstrip(";")), conn, params=params)
    return df, raw_sql


def get_top_skills_analytics(
    branch_filter: str | None = None, limit: int = 10
) -> tuple[pd.DataFrame, str]:
    """Return top skills among placed students along with avg salary."""
    ensure_schema_initialized()
    extra_branch = "AND s.branch = :branch" if branch_filter and branch_filter != "All Branches" else ""
    params: dict[str, Any] = {"limit": limit}
    if extra_branch:
        params["branch"] = branch_filter

    raw_sql = f"""
SELECT
    sk.skill_name,
    COUNT(DISTINCT sk.reg_no) AS placed_student_count,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa
FROM student_skills sk
JOIN students s ON s.reg_no = sk.reg_no
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Placed'
{extra_branch}
GROUP BY sk.skill_name
ORDER BY placed_student_count DESC, avg_salary_lpa DESC
LIMIT :limit;
""".strip()
    with readonly_engine.connect() as conn:
        df = pd.read_sql(text(raw_sql.rstrip(";")), conn, params=params)
    return df, raw_sql


def validate_readonly_sql(sql: str) -> tuple[bool, str]:
    """Strict regex + SQL AST guardrail allowing only single read-only SELECT/WITH queries."""
    if not sql or not sql.strip():
        return False, "Generated SQL query is empty."

    cleaned = sqlparse.format(sql, strip_comments=True).strip()
    if not cleaned:
        return False, "SQL query contains only comments."

    # Block multiple statements (semicolon injection)
    parsed = [stmt for stmt in sqlparse.parse(cleaned) if stmt.tokens and str(stmt).strip(" ;\n\t")]
    if len(parsed) != 1:
        return False, "Only a single read-only SELECT statement is permitted."

    stmt = parsed[0]
    stmt_type = stmt.get_type()
    first_token = str(stmt.token_first(skip_cm=True, skip_ws=True) or "").upper()
    if stmt_type != "SELECT" and first_token != "WITH":
        return False, f"Blocked non-SELECT statement type: {stmt_type or first_token}."

    if FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        match = FORBIDDEN_SQL_KEYWORDS.search(cleaned)
        return False, f"Blocked forbidden keyword in SQL query: {match.group(0).upper()}."

    return True, cleaned.rstrip(";")


def _rule_based_nl_to_sql(question: str) -> str:
    """Deterministic fallback NL-to-SQL translator when HF_TOKEN is absent or unavailable."""
    q = question.lower().strip()

    # Optional branch filter detection from natural language
    branch_filter = ""
    if any(b in q for b in ("computer science", "cse", "sci&tech")):
        branch_filter = "AND s.branch = 'Computer Science'"
    elif any(b in q for b in ("commerce", "comm&mgmt")):
        branch_filter = "AND s.branch = 'Commerce & Management'"
    elif "information technology" in q or re.search(r"\bit\b", q):
        branch_filter = "AND s.branch = 'Information Technology'"
    elif "mechanical" in q or "mech" in q:
        branch_filter = "AND s.branch = 'Mechanical Engineering'"
    elif "electronics" in q or "ece" in q:
        branch_filter = "AND s.branch = 'Electronics & Communication'"
    elif re.search(r"\bmba\b", q) and "mba_p" not in q and "percentage" not in q:
        branch_filter = "AND s.branch = 'MBA'"

    # 1. Highest / Top salary / package / who got highest
    if any(k in q for k in ("highest", "top", "max", "best", "most")) and any(
        k in q for k in ("salary", "salry", "ctc", "package", "packeg", "pakage", "offer", "pay", "lpa", "who")
    ):
        return f"""
SELECT
    s.student_name,
    s.reg_no,
    s.branch,
    p.salary_lpa,
    s.cgpa,
    COALESCE(p.company_name, 'Campus Recruiter') AS company_name
FROM students s
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Placed'
  AND p.salary_lpa IS NOT NULL
  {branch_filter}
ORDER BY p.salary_lpa DESC
LIMIT 15
""".strip()

    # 2. Lowest / minimum salary
    if any(k in q for k in ("lowest", "min", "minimum", "least")) and any(
        k in q for k in ("salary", "salry", "ctc", "package", "packeg", "pakage", "lpa")
    ):
        return f"""
SELECT
    s.student_name,
    s.reg_no,
    s.branch,
    p.salary_lpa,
    s.cgpa,
    COALESCE(p.company_name, 'Campus Recruiter') AS company_name
FROM students s
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Placed'
  AND p.salary_lpa IS NOT NULL
  {branch_filter}
ORDER BY p.salary_lpa ASC
LIMIT 15
""".strip()

    # 3. Unplaced / not placed students
    if any(k in q for k in ("unplaced", "not placed", "without offer", "no offer")):
        return f"""
SELECT
    s.student_name,
    s.reg_no,
    s.branch,
    s.cgpa,
    s.internships_count,
    p.placement_status
FROM students s
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Unplaced'
  {branch_filter}
ORDER BY s.cgpa DESC
LIMIT 25
""".strip()

    # 4. Skills analytics
    if any(k in q for k in ("skill", "tech", "python", "sql", "java", "excel")):
        return f"""
SELECT
    sk.skill_name,
    COUNT(DISTINCT sk.reg_no) AS placed_students,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa
FROM student_skills sk
JOIN students s ON s.reg_no = sk.reg_no
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Placed'
  {branch_filter}
GROUP BY sk.skill_name
ORDER BY placed_students DESC
LIMIT 10
""".strip()

    # 5. Internships / work experience
    if any(k in q for k in ("internship", "workex", "work ex", "experience")):
        return """
SELECT
    CASE WHEN s.internships_count > 0 THEN 'Has Internships/WorkEx' ELSE 'No Internships' END AS experience_group,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
GROUP BY experience_group
ORDER BY placement_rate_pct DESC
""".strip()

    # 6. CGPA threshold (e.g., "students with cgpa above 8")
    cgpa_match = re.search(r"(?:cgpa|gpa)\s*(?:>|above|greater than|>=|over)\s*(\d+(?:\.\d+)?)", q)
    if cgpa_match:
        threshold = float(cgpa_match.group(1))
        return f"""
SELECT
    s.student_name,
    s.reg_no,
    s.branch,
    s.cgpa,
    p.placement_status,
    p.salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
WHERE s.cgpa >= {threshold}
  {branch_filter}
ORDER BY s.cgpa DESC
LIMIT 25
""".strip()

    # 7. CGPA bands
    if any(k in q for k in ("cgpa", "grade", "score", "marks")):
        return """
SELECT
    CASE
        WHEN s.cgpa < 6.0 THEN '< 6.0'
        WHEN s.cgpa < 7.0 THEN '6.0 - 6.99'
        WHEN s.cgpa < 8.0 THEN '7.0 - 7.99'
        ELSE '8.0+'
    END AS cgpa_band,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS placement_rate_pct,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
GROUP BY cgpa_band
ORDER BY placement_rate_pct DESC
""".strip()

    # 8. Companies
    if any(k in q for k in ("company", "companies", "recruiter", "recruiters")):
        return """
SELECT
    COALESCE(p.company_name, 'Unspecified Recruiter') AS company_name,
    COUNT(*) AS hires_count,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa,
    ROUND(MAX(p.salary_lpa), 2) AS max_salary_lpa
FROM placements p
WHERE p.placement_status = 'Placed'
GROUP BY COALESCE(p.company_name, 'Unspecified Recruiter')
ORDER BY hires_count DESC, avg_salary_lpa DESC
LIMIT 15
""".strip()

    # 9. Overall counts / how many placed / summary
    if any(k in q for k in ("how many", "total", "count", "summary", "overall", "average salary", "avg salary")):
        if "branch" not in q and "dept" not in q:
            return """
SELECT
    p.placement_status,
    COUNT(*) AS student_count,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa,
    ROUND(MAX(p.salary_lpa), 2) AS max_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
GROUP BY p.placement_status
ORDER BY student_count DESC
""".strip()

    # 10. General salary / package ranking
    if any(k in q for k in ("salary", "salry", "ctc", "package", "packeg", "pakage", "lpa")):
        return f"""
SELECT
    s.student_name,
    s.reg_no,
    s.branch,
    p.salary_lpa,
    s.cgpa,
    COALESCE(p.company_name, 'Campus Recruiter') AS company_name
FROM students s
JOIN placements p ON p.reg_no = s.reg_no
WHERE p.placement_status = 'Placed'
  AND p.salary_lpa IS NOT NULL
  {branch_filter}
ORDER BY p.salary_lpa DESC
LIMIT 15
""".strip()

    # 11. Specialisation
    if "specialisation" in q or "specialization" in q or "mkt" in q:
        return """
SELECT
    COALESCE(s.specialisation, 'Unspecified') AS specialisation,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS placement_rate_pct,
    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
GROUP BY s.specialisation
ORDER BY placement_rate_pct DESC
""".strip()

    # 12. Default: Branch breakdown
    return """
SELECT
    s.branch,
    COUNT(*) AS total_students,
    SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    ROUND(100.0 * SUM(CASE WHEN p.placement_status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placement_status = 'Placed' THEN p.salary_lpa END), 2) AS avg_salary_lpa
FROM students s
LEFT JOIN placements p ON p.reg_no = s.reg_no
GROUP BY s.branch
ORDER BY placement_rate_pct DESC
""".strip()


def _generate_sql_with_hf(question: str) -> tuple[str | None, str]:
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        return None, "HF_TOKEN not set; used local NL-to-SQL fallback."

    prompt = (
        "Convert the user's analytics question into a single PostgreSQL read-only SELECT query.\n"
        f"{SCHEMA_DESCRIPTION}\n"
        "Rules:\n"
        "- Output ONLY the SQL query (no markdown, no explanation).\n"
        "- Strictly read-only SELECT or WITH query.\n"
        "- Limit detailed student lists to 50 rows.\n"
        f"Question: {question}\nSQL:"
    )
    try:
        client = InferenceClient(model=HF_MODEL_ID, token=token, timeout=20)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=350,
            temperature=0.0,
        )
        content = response.choices[0].message.content or ""
        # Strip markdown fences if model emits them
        content = re.sub(r"^```(?:sql)?\s*", "", content.strip(), flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content.strip())
        return content.strip(), f"Generated via {HF_MODEL_ID}."
    except Exception as exc:
        return None, f"HF Inference unavailable ({type(exc).__name__}); used local NL-to-SQL fallback."


def run_ai_analyst(question: str) -> dict[str, Any]:
    """Translate a plain-English question to guarded read-only SQL and execute it."""
    ensure_schema_initialized()
    q = (question or "").strip()
    if not q:
        return {
            "ok": False,
            "error": "Please enter a question.",
            "sql": "",
            "df": pd.DataFrame(),
            "source_note": "",
        }

    # Block direct destructive prompt attempts early if the user literally pastes DML/DDL
    if FORBIDDEN_SQL_KEYWORDS.search(q) and any(
        w in q.upper() for w in ("TABLE ", "FROM ", "INTO ", "STUDENTS", "PLACEMENTS")
    ):
        match = FORBIDDEN_SQL_KEYWORDS.search(q)
        return {
            "ok": False,
            "error": f"Guardrail blocked potentially destructive request ({match.group(0).upper()}).",
            "sql": "",
            "df": pd.DataFrame(),
            "source_note": "Blocked by SQL safety guardrail.",
        }

    llm_sql, note = _generate_sql_with_hf(q)
    sql_candidate = llm_sql if llm_sql else _rule_based_nl_to_sql(q)

    is_valid, result_or_err = validate_readonly_sql(sql_candidate)
    if not is_valid:
        return {
            "ok": False,
            "error": result_or_err,
            "sql": sql_candidate,
            "df": pd.DataFrame(),
            "source_note": note,
        }

    safe_sql = result_or_err
    try:
        with readonly_engine.connect() as conn:
            df = pd.read_sql(text(safe_sql), conn)
        return {
            "ok": True,
            "error": None,
            "sql": safe_sql,
            "df": df,
            "source_note": note,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Query execution failed: {exc}",
            "sql": safe_sql,
            "df": pd.DataFrame(),
            "source_note": note,
        }
