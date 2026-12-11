"""Direct PostgreSQL student search service with pg_trgm fuzzy matching and PDF/CSV export."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import text

from db import ensure_schema_initialized, is_postgres, readonly_engine

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def search_students(query: str, limit: int = 25) -> pd.DataFrame:
    """Search students by Name or RegNo using parameterized ILIKE + pg_trgm similarity()."""
    ensure_schema_initialized()
    q = (query or "").strip()

    if not q:
        return list_recent_students(limit=limit)

    like_q = f"%{q}%"
    prefix_q = f"{q}%"

    if is_postgres():
        sql = text(
            """
            SELECT
                s.reg_no,
                s.student_name,
                s.branch,
                s.cgpa,
                s.tenth_pct,
                s.twelfth_pct,
                s.etest_pct,
                s.mba_pct,
                s.backlogs,
                s.internships_count,
                s.specialisation,
                COALESCE(p.placement_status, 'Unplaced') AS placement_status,
                p.company_name,
                p.job_role,
                p.salary_lpa,
                p.offer_date,
                COALESCE(STRING_AGG(DISTINCT sk.skill_name, ', '), '') AS skills,
                ROUND(GREATEST(similarity(s.student_name, :q), similarity(s.reg_no, :q))::numeric, 3) AS match_score
            FROM students s
            LEFT JOIN placements p ON p.reg_no = s.reg_no
            LEFT JOIN student_skills sk ON sk.reg_no = s.reg_no
            WHERE s.reg_no ILIKE :like_q
               OR s.student_name ILIKE :like_q
               OR similarity(s.student_name, :q) > 0.20
               OR similarity(s.reg_no, :q) > 0.25
            GROUP BY
                s.reg_no, s.student_name, s.branch, s.cgpa, s.tenth_pct, s.twelfth_pct,
                s.etest_pct, s.mba_pct, s.backlogs, s.internships_count, s.specialisation,
                p.placement_status, p.company_name, p.job_role, p.salary_lpa, p.offer_date
            ORDER BY
                CASE
                    WHEN LOWER(s.reg_no) = LOWER(:q) THEN 3
                    WHEN LOWER(s.student_name) = LOWER(:q) THEN 2
                    WHEN s.reg_no ILIKE :prefix_q OR s.student_name ILIKE :prefix_q THEN 1
                    ELSE 0
                END DESC,
                match_score DESC,
                s.student_name ASC
            LIMIT :limit
            """
        )
    else:
        sql = text(
            """
            SELECT
                s.reg_no,
                s.student_name,
                s.branch,
                s.cgpa,
                s.tenth_pct,
                s.twelfth_pct,
                s.etest_pct,
                s.mba_pct,
                s.backlogs,
                s.internships_count,
                s.specialisation,
                COALESCE(p.placement_status, 'Unplaced') AS placement_status,
                p.company_name,
                p.job_role,
                p.salary_lpa,
                p.offer_date,
                COALESCE(GROUP_CONCAT(DISTINCT sk.skill_name), '') AS skills,
                ROUND(MAX(similarity(s.student_name, :q), similarity(s.reg_no, :q)), 3) AS match_score
            FROM students s
            LEFT JOIN placements p ON p.reg_no = s.reg_no
            LEFT JOIN student_skills sk ON sk.reg_no = s.reg_no
            WHERE LOWER(s.reg_no) LIKE LOWER(:like_q)
               OR LOWER(s.student_name) LIKE LOWER(:like_q)
               OR similarity(s.student_name, :q) > 0.20
               OR similarity(s.reg_no, :q) > 0.25
            GROUP BY
                s.reg_no, s.student_name, s.branch, s.cgpa, s.tenth_pct, s.twelfth_pct,
                s.etest_pct, s.mba_pct, s.backlogs, s.internships_count, s.specialisation,
                p.placement_status, p.company_name, p.job_role, p.salary_lpa, p.offer_date
            ORDER BY
                CASE
                    WHEN LOWER(s.reg_no) = LOWER(:q) THEN 3
                    WHEN LOWER(s.student_name) = LOWER(:q) THEN 2
                    WHEN LOWER(s.reg_no) LIKE LOWER(:prefix_q)
                      OR LOWER(s.student_name) LIKE LOWER(:prefix_q) THEN 1
                    ELSE 0
                END DESC,
                match_score DESC,
                s.student_name ASC
            LIMIT :limit
            """
        )

    with readonly_engine.connect() as conn:
        return pd.read_sql(
            sql,
            conn,
            params={"q": q, "like_q": like_q, "prefix_q": prefix_q, "limit": limit},
        )


def list_recent_students(limit: int = 25) -> pd.DataFrame:
    """Return a clean sample list of students when the search bar is empty."""
    ensure_schema_initialized()
    agg_expr = (
        "COALESCE(STRING_AGG(DISTINCT sk.skill_name, ', '), '')"
        if is_postgres()
        else "COALESCE(GROUP_CONCAT(DISTINCT sk.skill_name), '')"
    )
    sql = text(
        f"""
        SELECT
            s.reg_no,
            s.student_name,
            s.branch,
            s.cgpa,
            s.tenth_pct,
            s.twelfth_pct,
            s.etest_pct,
            s.mba_pct,
            s.backlogs,
            s.internships_count,
            s.specialisation,
            COALESCE(p.placement_status, 'Unplaced') AS placement_status,
            p.company_name,
            p.job_role,
            p.salary_lpa,
            p.offer_date,
            {agg_expr} AS skills
        FROM students s
        LEFT JOIN placements p ON p.reg_no = s.reg_no
        LEFT JOIN student_skills sk ON sk.reg_no = s.reg_no
        GROUP BY
            s.reg_no, s.student_name, s.branch, s.cgpa, s.tenth_pct, s.twelfth_pct,
            s.etest_pct, s.mba_pct, s.backlogs, s.internships_count, s.specialisation,
            p.placement_status, p.company_name, p.job_role, p.salary_lpa, p.offer_date
        ORDER BY s.reg_no ASC
        LIMIT :limit
        """
    )
    with readonly_engine.connect() as conn:
        return pd.read_sql(sql, conn, params={"limit": limit})


def get_student_profile(reg_no: str) -> dict[str, Any] | None:
    """Fetch a single student's full normalized profile dictionary."""
    df = search_students(reg_no, limit=1)
    if df.empty:
        return None
    exact = df[df["reg_no"].str.lower() == reg_no.strip().lower()]
    row = exact.iloc[0] if not exact.empty else df.iloc[0]
    return {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}


def export_student_csv(student: dict[str, Any]) -> bytes:
    """Serialize a student profile dictionary to UTF-8 CSV bytes."""
    buf = io.StringIO()
    clean_dict = {k: ("" if v is None else v) for k, v in student.items() if k != "match_score"}
    writer = csv.DictWriter(buf, fieldnames=list(clean_dict.keys()))
    writer.writeheader()
    writer.writerow(clean_dict)
    return buf.getvalue().encode("utf-8")


def export_student_pdf(student: dict[str, Any]) -> bytes:
    """Generate a formatted ReportLab PDF profile sheet for a single student."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ProfileTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ProfileSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )

    def _fmt(val: Any, suffix: str = "") -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)) or str(val).strip() == "":
            return "N/A"
        return f"{val}{suffix}"

    elements: list[Any] = [
        Paragraph("Campus Placement Student Profile", title_style),
        Paragraph(
            f"<b>{_fmt(student.get('student_name'))}</b> &nbsp;|&nbsp; "
            f"Reg No: <b>{_fmt(student.get('reg_no'))}</b> &nbsp;|&nbsp; "
            f"Branch: {_fmt(student.get('branch'))}",
            subtitle_style,
        ),
    ]

    sections = [
        (
            "Academic Summary",
            [
                ["CGPA (10-pt)", _fmt(student.get("cgpa")), "10th Percentage", _fmt(student.get("tenth_pct"), "%")],
                ["12th Percentage", _fmt(student.get("twelfth_pct"), "%"), "E-Test Score", _fmt(student.get("etest_pct"), "%")],
                ["MBA Percentage", _fmt(student.get("mba_pct"), "%"), "Backlogs", _fmt(student.get("backlogs"))],
                ["Specialisation", _fmt(student.get("specialisation")), "Internships", _fmt(student.get("internships_count"))],
            ],
        ),
        (
            "Skills & Competencies",
            [
                ["Skills", _fmt(student.get("skills"))],
            ],
        ),
        (
            "Placement Outcome",
            [
                ["Status", _fmt(student.get("placement_status")), "Salary (CTC)", _fmt(student.get("salary_lpa"), " LPA")],
                ["Company", _fmt(student.get("company_name")), "Job Role", _fmt(student.get("job_role"))],
                ["Offer Date", _fmt(student.get("offer_date")), "", ""],
            ],
        ),
    ]

    for header, rows in sections:
        elements.append(Paragraph(header, section_style))
        col_widths = [3.5 * cm, 5.0 * cm, 3.5 * cm, 5.0 * cm] if len(rows[0]) == 4 else [3.5 * cm, 13.5 * cm]
        table = Table(rows, colWidths=col_widths)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")) if len(rows[0]) == 4 else ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold") if len(rows[0]) == 4 else ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        elements.append(table)
        elements.append(Spacer(1, 8))

    doc.build(elements)
    return buf.getvalue()


def save_report_file(filename: str, content: bytes) -> Path:
    """Persist a generated report inside the project's reports/ directory."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target = REPORTS_DIR / Path(filename).name
    target.write_bytes(content)
    return target


def export_all_students_csv() -> bytes:
    """Export all normalized student, skill, and placement records to UTF-8 CSV bytes."""
    df = list_recent_students(limit=100000)
    return df.to_csv(index=False).encode("utf-8")


def export_analytics_report_pdf(
    kpis: dict[str, Any],
    branch_df: pd.DataFrame,
    cgpa_df: pd.DataFrame,
    intern_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    branch_label: str = "All Branches",
) -> bytes:
    """Generate a full Campus Placement Analytics summary PDF using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )

    def _df_table(df: pd.DataFrame, headers: list[str], cols: list[str]) -> Table:
        rows = [headers]
        for _, r in df.iterrows():
            rows.append(["N/A" if pd.isna(r.get(c)) else str(r.get(c)) for c in cols])
        if len(rows) == 1:
            rows.append(["No data"] + [""] * (len(headers) - 1))
        width = 17.4 * cm / len(headers)
        tbl = Table(rows, colWidths=[width] * len(headers))
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return tbl

    elements: list[Any] = [
        Paragraph("Campus Placement Analytics Summary Report", title_style),
        Paragraph(f"Scope: <b>{branch_label}</b>", sub_style),
        Paragraph("Executive KPIs", h2_style),
    ]

    kpi_rows = [
        ["Total Students", str(kpis.get("total_students", 0)), "Placed Students", str(kpis.get("placed_students", 0))],
        ["Placement Rate", f"{kpis.get('placement_rate_pct', 0):.2f}%", "Highest CTC", f"{kpis.get('highest_ctc_lpa', 0):.2f} LPA"],
        ["Average CTC", f"{kpis.get('avg_ctc_lpa', 0):.2f} LPA", "", ""],
    ]
    kpi_table = Table(kpi_rows, colWidths=[4.0 * cm, 4.7 * cm, 4.0 * cm, 4.7 * cm])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.extend([kpi_table, Spacer(1, 8)])

    elements.append(Paragraph("Branch-Wise Placement Performance", h2_style))
    elements.append(
        _df_table(
            branch_df,
            ["Branch", "Total", "Placed", "Rate %", "Avg LPA", "Max LPA"],
            ["branch", "total_students", "placed_students", "placement_rate_pct", "avg_salary_lpa", "max_salary_lpa"],
        )
    )

    elements.append(Paragraph("CGPA Bands vs. Placement & Salary", h2_style))
    elements.append(
        _df_table(
            cgpa_df,
            ["CGPA Band", "Total", "Placed", "Rate %", "Avg LPA"],
            ["cgpa_band", "total_students", "placed_students", "placement_rate_pct", "avg_salary_lpa"],
        )
    )

    elements.append(Paragraph("Internships / WorkEx vs. Placement & Salary", h2_style))
    elements.append(
        _df_table(
            intern_df,
            ["Experience", "Total", "Placed", "Rate %", "Avg LPA"],
            ["internship_bucket", "total_students", "placed_students", "placement_rate_pct", "avg_salary_lpa"],
        )
    )

    elements.append(Paragraph("Top Skills Among Placed Students", h2_style))
    elements.append(
        _df_table(
            skills_df,
            ["Skill", "Placed Count", "Avg LPA"],
            ["skill_name", "placed_student_count", "avg_salary_lpa"],
        )
    )

    doc.build(elements)
    return buf.getvalue()
