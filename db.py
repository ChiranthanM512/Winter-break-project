"""Database engine management and atomic transactional upsert utilities."""

from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
LOCAL_SQLITE_PATH = BASE_DIR / "local_placement.db"
SCHEMA_SQL_PATH = BASE_DIR / "schema.sql"


def _is_configured_pg_url(url: str | None) -> bool:
    """Return True if a PostgreSQL connection URL is set and not a placeholder."""
    if not url:
        return False
    lowered = url.strip().lower()
    if not lowered.startswith("postgresql"):
        return False
    placeholders = ("your_password", "your_project_ref", "your_readonly_password")
    return not any(p in lowered for p in placeholders)


def _register_sqlite_functions(dbapi_conn: Any, _connection_record: Any) -> None:
    """Register PostgreSQL-like helper functions for local SQLite fallback mode."""

    def similarity(a: str | None, b: str | None) -> float:
        if not a or not b:
            return 0.0
        return float(difflib.SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio())

    dbapi_conn.create_function("similarity", 2, similarity)


def _enforce_sqlite_readonly(
    _conn: Any, _cursor: Any, statement: str, _parameters: Any, _context: Any, _executemany: bool
) -> None:
    """Enforce read-only queries on the local SQLite readonly_engine."""
    stripped = statement.strip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH") or stripped.startswith("PRAGMA")):
        raise PermissionError("Read-only engine rejected write statement.")


def _create_engines() -> tuple[Engine, Engine, str]:
    writer_url = os.getenv("SUPABASE_WRITER_URL", "").strip()
    readonly_url = os.getenv("SUPABASE_READONLY_URL", "").strip()

    if _is_configured_pg_url(writer_url):
        w_engine = create_engine(writer_url, pool_pre_ping=True, future=True)
        ro_url = readonly_url if _is_configured_pg_url(readonly_url) else writer_url
        r_engine = create_engine(ro_url, pool_pre_ping=True, future=True)
        return w_engine, r_engine, "postgresql"

    sqlite_url = f"sqlite:///{LOCAL_SQLITE_PATH.as_posix()}"
    w_engine = create_engine(
        sqlite_url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    r_engine = create_engine(
        sqlite_url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    event.listen(w_engine, "connect", _register_sqlite_functions)
    event.listen(r_engine, "connect", _register_sqlite_functions)
    event.listen(r_engine, "before_cursor_execute", _enforce_sqlite_readonly)
    return w_engine, r_engine, "sqlite"


writer_engine, readonly_engine, DB_BACKEND = _create_engines()


def is_postgres() -> bool:
    """Return True when connected to PostgreSQL/Supabase."""
    return DB_BACKEND == "postgresql"


def _init_sqlite_schema() -> None:
    ddl_statements = [
        """
        CREATE TABLE IF NOT EXISTS students (
            reg_no TEXT PRIMARY KEY,
            student_name TEXT NOT NULL,
            branch TEXT NOT NULL,
            cgpa REAL,
            tenth_pct REAL,
            twelfth_pct REAL,
            etest_pct REAL,
            mba_pct REAL,
            backlogs INTEGER NOT NULL DEFAULT 0,
            internships_count INTEGER NOT NULL DEFAULT 0,
            specialisation TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS student_skills (
            reg_no TEXT NOT NULL REFERENCES students(reg_no) ON DELETE CASCADE,
            skill_name TEXT NOT NULL,
            PRIMARY KEY (reg_no, skill_name)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS placements (
            placement_id INTEGER PRIMARY KEY AUTOINCREMENT,
            reg_no TEXT NOT NULL UNIQUE REFERENCES students(reg_no) ON DELETE CASCADE,
            placement_status TEXT NOT NULL,
            company_name TEXT,
            job_role TEXT,
            salary_lpa REAL,
            offer_date TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS upload_logs (
            batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            rows_processed INTEGER NOT NULL DEFAULT 0,
            rows_flagged INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL
        )
        """,
    ]
    with writer_engine.begin() as conn:
        conn.execute(text("PRAGMA foreign_keys = ON;"))
        for stmt in ddl_statements:
            conn.execute(text(stmt))


def ensure_schema_initialized() -> None:
    """Ensure core tables exist in the configured database backend."""
    if is_postgres():
        # Execute core table & index DDL idempotently; role creation may require superuser on hosted DBs
        pg_statements = [
            "CREATE EXTENSION IF NOT EXISTS pg_trgm;",
            """
            CREATE TABLE IF NOT EXISTS students (
                reg_no VARCHAR(64) PRIMARY KEY,
                student_name VARCHAR(200) NOT NULL,
                branch VARCHAR(120) NOT NULL,
                cgpa NUMERIC(4, 2) CHECK (cgpa >= 0 AND cgpa <= 10),
                tenth_pct NUMERIC(5, 2) CHECK (tenth_pct >= 0 AND tenth_pct <= 100),
                twelfth_pct NUMERIC(5, 2) CHECK (twelfth_pct >= 0 AND twelfth_pct <= 100),
                etest_pct NUMERIC(5, 2) CHECK (etest_pct >= 0 AND etest_pct <= 100),
                mba_pct NUMERIC(5, 2) CHECK (mba_pct >= 0 AND mba_pct <= 100),
                backlogs INTEGER NOT NULL DEFAULT 0 CHECK (backlogs >= 0),
                internships_count INTEGER NOT NULL DEFAULT 0 CHECK (internships_count >= 0),
                specialisation VARCHAR(120),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS student_skills (
                reg_no VARCHAR(64) NOT NULL REFERENCES students(reg_no) ON DELETE CASCADE,
                skill_name VARCHAR(100) NOT NULL,
                PRIMARY KEY (reg_no, skill_name)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS placements (
                placement_id BIGSERIAL PRIMARY KEY,
                reg_no VARCHAR(64) NOT NULL UNIQUE REFERENCES students(reg_no) ON DELETE CASCADE,
                placement_status VARCHAR(32) NOT NULL CHECK (placement_status IN ('Placed', 'Unplaced')),
                company_name VARCHAR(200),
                job_role VARCHAR(200),
                salary_lpa NUMERIC(8, 2) CHECK (salary_lpa IS NULL OR salary_lpa >= 0),
                offer_date DATE
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS upload_logs (
                batch_id BIGSERIAL PRIMARY KEY,
                filename VARCHAR(255) NOT NULL,
                uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                rows_processed INTEGER NOT NULL DEFAULT 0,
                rows_flagged INTEGER NOT NULL DEFAULT 0,
                status VARCHAR(64) NOT NULL
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_students_reg_no_btree ON students USING BTREE (reg_no);",
            "CREATE INDEX IF NOT EXISTS idx_students_name_btree ON students USING BTREE (student_name);",
            "CREATE INDEX IF NOT EXISTS idx_students_branch_btree ON students USING BTREE (branch);",
            "CREATE INDEX IF NOT EXISTS idx_students_reg_no_trgm ON students USING GIN (reg_no gin_trgm_ops);",
            "CREATE INDEX IF NOT EXISTS idx_students_name_trgm ON students USING GIN (student_name gin_trgm_ops);",
            "CREATE INDEX IF NOT EXISTS idx_student_skills_skill_name ON student_skills USING BTREE (skill_name);",
            "CREATE INDEX IF NOT EXISTS idx_placements_status ON placements USING BTREE (placement_status);",
        ]
        with writer_engine.begin() as conn:
            for stmt in pg_statements:
                conn.execute(text(stmt))
    else:
        _init_sqlite_schema()


def upsert_placement_records(
    records: list[dict[str, Any]],
    filename: str,
    rows_flagged: int = 0,
    status: str = "Completed",
) -> dict[str, Any]:
    """Atomically upsert normalized student, skill, and placement records, then log the batch."""
    ensure_schema_initialized()

    student_upsert_sql = text(
        """
        INSERT INTO students (
            reg_no, student_name, branch, cgpa, tenth_pct, twelfth_pct,
            etest_pct, mba_pct, backlogs, internships_count, specialisation, updated_at
        ) VALUES (
            :reg_no, :student_name, :branch, :cgpa, :tenth_pct, :twelfth_pct,
            :etest_pct, :mba_pct, :backlogs, :internships_count, :specialisation, CURRENT_TIMESTAMP
        )
        ON CONFLICT (reg_no) DO UPDATE SET
            student_name = EXCLUDED.student_name,
            branch = EXCLUDED.branch,
            cgpa = EXCLUDED.cgpa,
            tenth_pct = EXCLUDED.tenth_pct,
            twelfth_pct = EXCLUDED.twelfth_pct,
            etest_pct = EXCLUDED.etest_pct,
            mba_pct = EXCLUDED.mba_pct,
            backlogs = EXCLUDED.backlogs,
            internships_count = EXCLUDED.internships_count,
            specialisation = EXCLUDED.specialisation,
            updated_at = CURRENT_TIMESTAMP
        """
    )

    delete_skills_sql = text("DELETE FROM student_skills WHERE reg_no = :reg_no")
    insert_skill_sql = text(
        """
        INSERT INTO student_skills (reg_no, skill_name)
        VALUES (:reg_no, :skill_name)
        ON CONFLICT (reg_no, skill_name) DO NOTHING
        """
    )

    placement_upsert_sql = text(
        """
        INSERT INTO placements (
            reg_no, placement_status, company_name, job_role, salary_lpa, offer_date
        ) VALUES (
            :reg_no, :placement_status, :company_name, :job_role, :salary_lpa, :offer_date
        )
        ON CONFLICT (reg_no) DO UPDATE SET
            placement_status = EXCLUDED.placement_status,
            company_name = EXCLUDED.company_name,
            job_role = EXCLUDED.job_role,
            salary_lpa = EXCLUDED.salary_lpa,
            offer_date = EXCLUDED.offer_date
        """
    )

    log_insert_sql = text(
        """
        INSERT INTO upload_logs (filename, rows_processed, rows_flagged, status)
        VALUES (:filename, :rows_processed, :rows_flagged, :status)
        """
    )

    rows_processed = len(records)
    with writer_engine.begin() as conn:
        for rec in records:
            reg_no = rec["reg_no"]
            conn.execute(
                student_upsert_sql,
                {
                    "reg_no": reg_no,
                    "student_name": rec["student_name"],
                    "branch": rec["branch"],
                    "cgpa": rec.get("cgpa"),
                    "tenth_pct": rec.get("tenth_pct"),
                    "twelfth_pct": rec.get("twelfth_pct"),
                    "etest_pct": rec.get("etest_pct"),
                    "mba_pct": rec.get("mba_pct"),
                    "backlogs": int(rec.get("backlogs") or 0),
                    "internships_count": int(rec.get("internships_count") or 0),
                    "specialisation": rec.get("specialisation"),
                },
            )

            skills = rec.get("skills") or []
            if skills:
                conn.execute(delete_skills_sql, {"reg_no": reg_no})
                for skill in skills:
                    clean_skill = str(skill).strip()
                    if clean_skill:
                        conn.execute(
                            insert_skill_sql,
                            {"reg_no": reg_no, "skill_name": clean_skill},
                        )

            placement_status = rec.get("placement_status", "Unplaced")
            salary_lpa = rec.get("salary_lpa") if placement_status == "Placed" else None
            offer_date = rec.get("offer_date")
            if offer_date is not None and str(offer_date).strip() == "":
                offer_date = None

            conn.execute(
                placement_upsert_sql,
                {
                    "reg_no": reg_no,
                    "placement_status": placement_status,
                    "company_name": rec.get("company_name"),
                    "job_role": rec.get("job_role"),
                    "salary_lpa": salary_lpa,
                    "offer_date": offer_date,
                },
            )

        conn.execute(
            log_insert_sql,
            {
                "filename": filename,
                "rows_processed": rows_processed,
                "rows_flagged": rows_flagged,
                "status": status,
            },
        )

    return {
        "filename": filename,
        "rows_processed": rows_processed,
        "rows_flagged": rows_flagged,
        "status": status,
    }


def get_upload_logs(limit: int = 25) -> pd.DataFrame:
    """Return recent upload audit logs using the read-only engine."""
    ensure_schema_initialized()
    query = text(
        """
        SELECT batch_id, filename, uploaded_at, rows_processed, rows_flagged, status
        FROM upload_logs
        ORDER BY uploaded_at DESC, batch_id DESC
        LIMIT :limit
        """
    )
    with readonly_engine.connect() as conn:
        return pd.read_sql(query, conn, params={"limit": limit})
