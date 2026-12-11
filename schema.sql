-- Campus Placement Data Analytics, Student Search, and Placement Prediction System
-- PostgreSQL / Supabase Schema

-- 1. Enable pg_trgm extension for fast fuzzy & partial search
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 2. Normalized Tables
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

CREATE TABLE IF NOT EXISTS student_skills (
    reg_no VARCHAR(64) NOT NULL REFERENCES students(reg_no) ON DELETE CASCADE,
    skill_name VARCHAR(100) NOT NULL,
    PRIMARY KEY (reg_no, skill_name)
);

CREATE TABLE IF NOT EXISTS placements (
    placement_id BIGSERIAL PRIMARY KEY,
    reg_no VARCHAR(64) NOT NULL UNIQUE REFERENCES students(reg_no) ON DELETE CASCADE,
    placement_status VARCHAR(32) NOT NULL CHECK (placement_status IN ('Placed', 'Unplaced')),
    company_name VARCHAR(200),
    job_role VARCHAR(200),
    salary_lpa NUMERIC(8, 2) CHECK (salary_lpa IS NULL OR salary_lpa >= 0),
    offer_date DATE
);

CREATE TABLE IF NOT EXISTS upload_logs (
    batch_id BIGSERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    rows_processed INTEGER NOT NULL DEFAULT 0,
    rows_flagged INTEGER NOT NULL DEFAULT 0,
    status VARCHAR(64) NOT NULL
);

-- 3. B-Tree and GIN (pg_trgm) Indexes
CREATE INDEX IF NOT EXISTS idx_students_reg_no_btree ON students USING BTREE (reg_no);
CREATE INDEX IF NOT EXISTS idx_students_name_btree ON students USING BTREE (student_name);
CREATE INDEX IF NOT EXISTS idx_students_branch_btree ON students USING BTREE (branch);

CREATE INDEX IF NOT EXISTS idx_students_reg_no_trgm ON students USING GIN (reg_no gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_students_name_trgm ON students USING GIN (student_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_student_skills_skill_name ON student_skills USING BTREE (skill_name);
CREATE INDEX IF NOT EXISTS idx_placements_status ON placements USING BTREE (placement_status);

-- 4. Role-Based Access Control (Read-Only Role)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_readonly') THEN
        CREATE ROLE app_readonly WITH LOGIN PASSWORD 'change_me_readonly_password';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO app_readonly;
GRANT SELECT ON students, student_skills, placements, upload_logs TO app_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO app_readonly;

REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON ALL TABLES IN SCHEMA public FROM app_readonly;
