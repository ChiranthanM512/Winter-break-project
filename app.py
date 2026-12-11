"""Campus Placement Data Analytics, Student Search, and Placement Prediction System."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text
import streamlit as st

from analytics_service import (
    get_available_branches,
    get_branch_analytics,
    get_cgpa_band_analytics,
    get_internship_analytics,
    get_kpis,
    get_top_skills_analytics,
    run_ai_analyst,
)
from db import ensure_schema_initialized, get_upload_logs, readonly_engine, upsert_placement_records
from ingestion_agent import ingest_file_to_db
from nlp_extractor import dataframe_to_upsert_records, extract_raw_text, extract_structured_from_text
from ml_model import DEFAULT_DATASET_PATH, predict_single_student, train_and_evaluate
from scheduler import scan_incoming_uploads
from search_service import (
    export_all_students_csv,
    export_analytics_report_pdf,
    export_student_csv,
    export_student_pdf,
    get_student_profile,
    save_report_file,
    search_students,
)

st.set_page_config(
    page_title="Campus Placement Portal",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_schema_initialized()

NAV_ITEMS = [
    ("📤 Upload & Ingestion", "Upload Data"),
    ("🔍 Student Search", "Student Search"),
    ("📊 Factor Analytics", "SQL Factor Analytics"),
    ("🤖 Placement Predictor", "Placement Prediction (ML)"),
    ("🧠 AI SQL Analyst", "AI Analyst"),
]


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hide default Streamlit footer & menu clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: rgba(11, 17, 32, 0.7); backdrop-filter: blur(8px);}

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #0B1120 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* Style sidebar radio as sleek navigation pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            width: 100%;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.35rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            background: rgba(30, 41, 59, 0.35);
            transition: all 0.18s ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            border-color: rgba(56, 189, 248, 0.45);
            background: rgba(56, 189, 248, 0.08);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.22) 0%, rgba(99, 102, 241, 0.18) 100%);
            border-color: #38BDF8;
            box-shadow: 0 4px 14px rgba(56, 189, 248, 0.15);
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #111C33 0%, #172554 55%, #0F172A 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        }
        .hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            margin-bottom: 0.3rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.9rem;
            color: #94A3B8;
            margin-top: 0.35rem;
        }
        .hero-pill {
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #E0F2FE;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Custom KPI cards */
        .kpi-card {
            background: #111C33;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-top: 3px solid var(--accent, #38BDF8);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.28);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.7rem;
            font-weight: 800;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        /* Profile & Skill pills */
        .skill-pill {
            display: inline-block;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.3);
            color: #BAE6FD;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
        .status-badge-placed {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .status-badge-unplaced {
            display: inline-block;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(245, 158, 11, 0.4);
            color: #FCD34D;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
        }

        /* Section cards */
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #E2E8F0;
            margin-bottom: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#38BDF8") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(eyebrow: str, title: str, subtitle: str, pill: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="hero-title">{html.escape(title)}</h1>
                <div class="hero-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div class="hero-pill">{html.escape(pill)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=20, r=20, t=42, b=24),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
        showlegend=False,
    )
    return fig


@st.cache_resource(show_spinner="Training leakage-free Placement Prediction model...")
def load_trained_ml_model(cache_key: str) -> dict[str, Any]:
    """Train the ML pipeline from Kaggle CSV (or DB records if CSV is unavailable)."""
    if DEFAULT_DATASET_PATH.exists():
        return train_and_evaluate(dataset_path=DEFAULT_DATASET_PATH)

    sql = text(
        """
        SELECT
            s.cgpa, s.tenth_pct, s.twelfth_pct, s.etest_pct, s.mba_pct,
            s.internships_count, s.branch, s.specialisation, p.placement_status
        FROM students s
        JOIN placements p ON p.reg_no = s.reg_no
        """
    )
    with readonly_engine.connect() as conn:
        db_df = pd.read_sql(sql, conn)
    if len(db_df) >= 20:
        return train_and_evaluate(df=db_df)
    raise FileNotFoundError(
        f"Kaggle dataset not found at {DEFAULT_DATASET_PATH} and database has fewer than 20 rows."
    )


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.25rem 0 0.75rem 0;">
                <div style="font-size: 1.2rem; font-weight: 800; color: #F8FAFC;">🎓 Placement Studio</div>
                <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">Analytics • Search • ML • AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [item[0] for item in NAV_ITEMS]
        selected_label = st.radio("Workspace Navigation", labels, label_visibility="collapsed")
        selected_key = dict(NAV_ITEMS)[selected_label]

        st.divider()
        kpis, _ = get_kpis("All Branches")
        st.markdown(
            f"""
            <div style="background: rgba(17, 28, 51, 0.9); border: 1px solid rgba(148, 163, 184, 0.16);
                        border-radius: 12px; padding: 0.85rem; margin-bottom: 0.9rem;">
                <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #38BDF8; font-weight: 700;">
                    Live Cohort Snapshot
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 0.55rem;">
                    <div>
                        <div style="font-size: 0.72rem; color: #94A3B8;">Students</div>
                        <div style="font-size: 1.15rem; font-weight: 800; color: #F8FAFC;">{kpis['total_students']}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.72rem; color: #94A3B8;">Placed</div>
                        <div style="font-size: 1.15rem; font-weight: 800; color: #10B981;">{kpis['placement_rate_pct']:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size: 0.72rem; color: #94A3B8;">Top CTC</div>
                        <div style="font-size: 1.15rem; font-weight: 800; color: #38BDF8;">{kpis['highest_ctc_lpa']:.1f}L</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Daily Folder Ingestion**")
        if st.button("Scan `incoming_uploads/` Now", width="stretch"):
            results = scan_incoming_uploads()
            if not results:
                st.info("No pending files in `incoming_uploads/`.")
            else:
                for res in results:
                    st.write(f"- **{res.get('filename')}**: {res.get('status')} ({res.get('rows_processed', 0)} rows)")
                st.rerun()

    return selected_key


def _render_upload_tab() -> None:
    _render_hero(
        "Data Pipeline & Ingestion",
        "Upload & Agentic Data Ingestion",
        "Normalize messy staff CSV/Excel sheets with LangGraph PII masking and atomic PostgreSQL upserts.",
        "LangGraph + Atomic Upsert",
    )

    col_left, col_right = st.columns([2, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Upload Daily Placement Spreadsheet</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Drop `.csv`, `.xlsx` spreadsheets or `.pdf`, `.docx`, `.txt` files",
                type=["csv", "xlsx", "xls", "pdf", "docx", "txt"],
            )
            if uploaded_file is not None and st.button("Process & Upsert Uploaded File", type="primary"):
                if uploaded_file.name.lower().endswith((".pdf", ".docx", ".txt")):
                    with st.spinner("Converting unstructured document via NLP & saving to database..."):
                        raw_txt = extract_raw_text(uploaded_file, uploaded_file.name)
                        extracted_df, nlp_note = extract_structured_from_text(raw_txt)
                        records = dataframe_to_upsert_records(extracted_df)
                        flagged = max(0, len(extracted_df) - len(records))
                        res = upsert_placement_records(
                            records=records,
                            filename=uploaded_file.name,
                            rows_flagged=flagged,
                            status="Completed (NLP)",
                        )
                    st.cache_resource.clear()
                    st.success(
                        f"Ingested **{res['filename']}**: {res['rows_processed']} rows upserted, "
                        f"{res['rows_flagged']} flagged ({res['status']})."
                    )
                    st.caption(f"NLP Notes: {nlp_note}")
                    if not extracted_df.empty:
                        with st.expander("View Structured Records Extracted from Document"):
                            st.dataframe(extracted_df, width="stretch", hide_index=True)
                else:
                    with st.spinner("Running LangGraph PII-masked ingestion & database upsert..."):
                        res = ingest_file_to_db(uploaded_file, filename=uploaded_file.name)
                    st.success(
                        f"Ingested **{res['filename']}**: {res['rows_processed']} rows upserted, "
                        f"{res['rows_flagged']} flagged ({res['status']})."
                    )
                    st.caption(f"Mapping Notes: {res['mapping_notes']}")
                    with st.expander("View Header Mapping & PII-Masked Sample"):
                        st.json({"header_mapping": res["header_mapping"], "masked_sample": res["masked_sample"]})
                    if res["flagged_rows"]:
                        st.warning("Some rows failed validation:")
                        st.dataframe(pd.DataFrame(res["flagged_rows"]), width="stretch")

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Kaggle Baseline Seeder</div>', unsafe_allow_html=True)
            st.caption(f"Source file: `{DEFAULT_DATASET_PATH.name}`")
            if st.button("Load Kaggle Baseline Dataset", type="primary", width="stretch"):
                if not DEFAULT_DATASET_PATH.exists():
                    st.error(f"`{DEFAULT_DATASET_PATH.name}` was not found in `{DEFAULT_DATASET_PATH.parent}`.")
                else:
                    with st.spinner("Seeding Kaggle baseline dataset into database..."):
                        with DEFAULT_DATASET_PATH.open("rb") as fh:
                            res = ingest_file_to_db(fh, filename=DEFAULT_DATASET_PATH.name)
                    st.success(
                        f"Loaded Kaggle baseline: **{res['rows_processed']}** students upserted, "
                        f"**{res['rows_flagged']}** flagged."
                    )
                    st.cache_resource.clear()
                    st.rerun()

    st.markdown("### Batch Ingestion Audit Log (`upload_logs`)")
    logs_df = get_upload_logs(limit=20)
    if logs_df.empty:
        st.info("No uploads logged yet. Load the Kaggle baseline dataset or upload a spreadsheet above.")
    else:
        st.dataframe(logs_df, width="stretch", hide_index=True)


def _render_search_tab() -> None:
    _render_hero(
        "Direct DBMS Lookup",
        "Student Search Engine",
        "Instant exact, partial, and fuzzy lookup by Name or Registration Number with PDF & CSV dossier export.",
        "ILIKE + pg_trgm",
    )

    with st.container(border=True):
        query = st.text_input(
            "Search by Student Name or Registration Number",
            placeholder="e.g., Aarav, KAG_001, Nikhil Reddy, or partial name...",
        )

    results_df = search_students(query, limit=30)
    if results_df.empty:
        st.warning("No matching student records found. Load data in Upload & Ingestion or refine your search.")
        return

    col_list, col_card = st.columns([1.15, 1.45], gap="large")

    with col_list:
        with st.container(border=True):
            st.markdown(f'<div class="section-title">Matching Records ({len(results_df)})</div>', unsafe_allow_html=True)
            display_cols = [
                c for c in ["reg_no", "student_name", "branch", "cgpa", "placement_status", "salary_lpa"]
                if c in results_df.columns
            ]
            st.dataframe(results_df[display_cols], width="stretch", hide_index=True, height=340)
            options = results_df.apply(lambda r: f"{r['reg_no']} — {r['student_name']}", axis=1).tolist()
            selected_label = st.selectbox("Inspect Student Dossier", options)

    selected_reg = selected_label.split(" — ")[0].strip()
    profile = get_student_profile(selected_reg)
    if not profile:
        return

    with col_card:
        with st.container(border=True):
            status_val = profile.get("placement_status") or "Unplaced"
            badge_cls = "status-badge-placed" if status_val == "Placed" else "status-badge-unplaced"
            salary_val = profile.get("salary_lpa")
            ctc_display = f"{salary_val:.2f} LPA" if salary_val is not None else "Unplaced / N/A"

            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom: 1rem;">
                    <div>
                        <div style="font-size:0.78rem; color:#38BDF8; font-weight:700;">{html.escape(str(profile['reg_no']))}</div>
                        <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC;">{html.escape(str(profile['student_name']))}</div>
                        <div style="font-size:0.86rem; color:#94A3B8;">{html.escape(str(profile.get('branch') or 'N/A'))} • {html.escape(str(profile.get('specialisation') or 'General'))}</div>
                    </div>
                    <span class="{badge_cls}">{html.escape(status_val)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            with m1:
                _render_kpi_card("CGPA", f"{profile.get('cgpa') if profile.get('cgpa') is not None else 'N/A'}", "10-point scale", "#38BDF8")
            with m2:
                _render_kpi_card("Internships", f"{profile.get('internships_count', 0)}", f"Backlogs: {profile.get('backlogs', 0)}", "#818CF8")
            with m3:
                _render_kpi_card("CTC Offer", ctc_display, str(profile.get("company_name") or "No recruiter"), "#10B981")

            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            with a1:
                st.markdown("**Academic Breakdown**")
                st.write(f"- **10th %:** {profile.get('tenth_pct') if profile.get('tenth_pct') is not None else 'N/A'}")
                st.write(f"- **12th %:** {profile.get('twelfth_pct') if profile.get('twelfth_pct') is not None else 'N/A'}")
                st.write(f"- **E-Test %:** {profile.get('etest_pct') if profile.get('etest_pct') is not None else 'N/A'}")
                st.write(f"- **MBA %:** {profile.get('mba_pct') if profile.get('mba_pct') is not None else 'N/A'}")
            with a2:
                st.markdown("**Placement Details**")
                st.write(f"- **Company:** {profile.get('company_name') or 'N/A'}")
                st.write(f"- **Role:** {profile.get('job_role') or 'N/A'}")
                st.write(f"- **Offer Date:** {profile.get('offer_date') or 'N/A'}")

            skills_str = profile.get("skills") or ""
            st.markdown("**Skills & Competencies**")
            if skills_str.strip():
                pills_html = "".join(
                    f'<span class="skill-pill">{html.escape(s.strip())}</span>'
                    for s in str(skills_str).split(",")
                    if s.strip()
                )
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.caption("No skills recorded.")

            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            dl1, dl2 = st.columns(2)
            with dl1:
                pdf_bytes = export_student_pdf(profile)
                pdf_name = f"{profile['reg_no']}_profile.pdf"
                st.download_button(
                    "Download PDF Dossier",
                    data=pdf_bytes,
                    file_name=pdf_name,
                    mime="application/pdf",
                    width="stretch",
                    on_click=save_report_file,
                    args=(pdf_name, pdf_bytes),
                )
            with dl2:
                csv_bytes = export_student_csv(profile)
                csv_name = f"{profile['reg_no']}_profile.csv"
                st.download_button(
                    "Download CSV Record",
                    data=csv_bytes,
                    file_name=csv_name,
                    mime="text/csv",
                    width="stretch",
                    on_click=save_report_file,
                    args=(csv_name, csv_bytes),
                )


def _render_analytics_tab() -> None:
    _render_hero(
        "Read-Only SQL Insights",
        "Campus Placement Factor Analytics",
        "Interactive breakdown of how CGPA, internships, skills, and branch drive placement outcomes and CTC.",
        "Read-Only Analytics",
    )

    f_col, rep1, rep2 = st.columns([1.6, 1, 1], vertical_alignment="bottom")
    with f_col:
        branches = ["All Branches"] + get_available_branches()
        selected_branch = st.selectbox("Filter Cohort by Branch", branches)

    kpis, _ = get_kpis(selected_branch)
    if kpis["total_students"] == 0:
        st.info("No student records in the database yet. Load data in Upload & Ingestion first.")
        return

    cgpa_df, _ = get_cgpa_band_analytics(selected_branch)
    intern_df, _ = get_internship_analytics(selected_branch)
    skills_df, _ = get_top_skills_analytics(selected_branch, limit=10)
    branch_df, _ = get_branch_analytics(selected_branch)

    with rep1:
        analytics_pdf = export_analytics_report_pdf(
            kpis=kpis,
            branch_df=branch_df,
            cgpa_df=cgpa_df,
            intern_df=intern_df,
            skills_df=skills_df,
            branch_label=selected_branch,
        )
        st.download_button(
            "Download Report (PDF)",
            data=analytics_pdf,
            file_name="campus_placement_report.pdf",
            mime="application/pdf",
            width="stretch",
            on_click=save_report_file,
            args=("campus_placement_report.pdf", analytics_pdf),
        )
    with rep2:
        all_csv = export_all_students_csv()
        st.download_button(
            "Export Dataset (CSV)",
            data=all_csv,
            file_name="campus_placement_students.csv",
            mime="text/csv",
            width="stretch",
            on_click=save_report_file,
            args=("campus_placement_students.csv", all_csv),
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Total Students", f"{kpis['total_students']}", f"{kpis['placed_students']} placed", "#38BDF8")
    with k2:
        _render_kpi_card("Placement Rate", f"{kpis['placement_rate_pct']:.2f}%", selected_branch, "#10B981")
    with k3:
        _render_kpi_card("Highest CTC", f"{kpis['highest_ctc_lpa']:.2f} LPA", "Top package offered", "#818CF8")
    with k4:
        _render_kpi_card("Average CTC", f"{kpis['avg_ctc_lpa']:.2f} LPA", "Mean placed salary", "#F59E0B")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        with st.container(border=True):
            st.markdown('<div class="section-title">CGPA Bands vs. Placement Rate</div>', unsafe_allow_html=True)
            if not cgpa_df.empty:
                fig_cgpa = px.bar(
                    cgpa_df,
                    x="cgpa_band",
                    y="placement_rate_pct",
                    text="placement_rate_pct",
                    hover_data=["avg_salary_lpa", "total_students", "placed_students"],
                    labels={"cgpa_band": "CGPA Band", "placement_rate_pct": "Placement Rate (%)", "avg_salary_lpa": "Avg Salary (LPA)"},
                    color_discrete_sequence=["#38BDF8"],
                )
                fig_cgpa.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_cgpa.update_layout(yaxis_range=[0, 110])
                st.plotly_chart(_style_plotly(fig_cgpa), width="stretch")

    with col2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Internships / WorkEx vs. Placement Rate</div>', unsafe_allow_html=True)
            if not intern_df.empty:
                fig_intern = px.bar(
                    intern_df,
                    x="internship_bucket",
                    y="placement_rate_pct",
                    text="placement_rate_pct",
                    hover_data=["avg_salary_lpa", "total_students", "placed_students"],
                    labels={"internship_bucket": "Experience", "placement_rate_pct": "Placement Rate (%)", "avg_salary_lpa": "Avg Salary (LPA)"},
                    color_discrete_sequence=["#10B981"],
                )
                fig_intern.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_intern.update_layout(yaxis_range=[0, 110])
                st.plotly_chart(_style_plotly(fig_intern), width="stretch")

    col3, col4 = st.columns(2, gap="large")
    with col3:
        with st.container(border=True):
            st.markdown('<div class="section-title">Top 10 Skills Among Placed Students</div>', unsafe_allow_html=True)
            if not skills_df.empty:
                fig_skills = px.bar(
                    skills_df.sort_values("placed_student_count", ascending=True),
                    x="placed_student_count",
                    y="skill_name",
                    orientation="h",
                    text="placed_student_count",
                    hover_data=["avg_salary_lpa"],
                    labels={"skill_name": "Skill", "placed_student_count": "Placed Students", "avg_salary_lpa": "Avg Salary (LPA)"},
                    color_discrete_sequence=["#6366F1"],
                )
                st.plotly_chart(_style_plotly(fig_skills), width="stretch")
            else:
                st.info("No placed student skill tags available for this filter.")

    with col4:
        with st.container(border=True):
            st.markdown('<div class="section-title">Branch vs. Placement Rate</div>', unsafe_allow_html=True)
            if not branch_df.empty:
                fig_branch = px.bar(
                    branch_df,
                    x="branch",
                    y="placement_rate_pct",
                    text="placement_rate_pct",
                    hover_data=["avg_salary_lpa", "max_salary_lpa", "total_students", "placed_students"],
                    labels={"branch": "Branch", "placement_rate_pct": "Placement Rate (%)", "avg_salary_lpa": "Avg Salary (LPA)"},
                    color_discrete_sequence=["#38BDF8"],
                )
                fig_branch.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_branch.update_layout(yaxis_range=[0, 110])
                st.plotly_chart(_style_plotly(fig_branch), width="stretch")


def _render_ml_tab() -> None:
    _render_hero(
        "Scikit-Learn Classification Pipeline",
        "Placement Prediction Studio",
        "Leakage-free RandomForest model trained on an 80/20 stratified split using strictly pre-placement features.",
        "80/20 Stratified Split",
    )

    try:
        cache_key = str(DEFAULT_DATASET_PATH.stat().st_mtime) if DEFAULT_DATASET_PATH.exists() else "db_fallback"
        model_info = load_trained_ml_model(cache_key)
    except Exception as exc:
        st.error(str(exc))
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_kpi_card("Test Accuracy", f"{model_info['accuracy_pct']:.2f}%", f"{model_info['test_size']} held-out samples", "#10B981")
    with m2:
        _render_kpi_card("Precision", f"{model_info['precision']:.3f}", "Positive predictive value", "#38BDF8")
    with m3:
        _render_kpi_card("Recall", f"{model_info['recall']:.3f}", "True positive rate", "#818CF8")
    with m4:
        _render_kpi_card("F1-Score", f"{model_info['f1_score']:.3f}", f"{model_info['train_size']} train samples", "#F59E0B")

    st.caption(f"Leakage guard — excluded columns: {', '.join(model_info['excluded_columns'])}")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Confusion Matrix (Held-Out Test Set)</div>', unsafe_allow_html=True)
            cm = model_info["confusion_matrix"]
            labels = model_info["labels"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=[f"Pred: {l}" for l in labels],
                    y=[f"Actual: {l}" for l in labels],
                    text=[[str(v) for v in row] for row in cm],
                    texttemplate="%{text}",
                    colorscale=[[0.0, "#0F172A"], [1.0, "#0284C7"]],
                    showscale=False,
                )
            )
            st.plotly_chart(_style_plotly(fig_cm, height=340), width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Feature Importance (Top Placement Drivers)</div>', unsafe_allow_html=True)
            fi_df = model_info["feature_importances"].head(10).sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                labels={"importance": "Importance Score", "feature": "Feature"},
                color_discrete_sequence=["#38BDF8"],
            )
            st.plotly_chart(_style_plotly(fig_fi, height=340), width="stretch")

    with st.container(border=True):
        st.markdown('<div class="section-title">Predict Student Placement Simulator</div>', unsafe_allow_html=True)
        with st.form("predict_student_form"):
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                cgpa = st.slider("Degree CGPA (10-pt)", 4.0, 10.0, 7.2, 0.1)
                tenth_pct = st.slider("10th Percentage", 40.0, 100.0, 75.0, 0.5)
            with f2:
                twelfth_pct = st.slider("12th Percentage", 40.0, 100.0, 74.0, 0.5)
                etest_pct = st.slider("E-Test / Aptitude %", 40.0, 100.0, 72.0, 0.5)
            with f3:
                mba_pct = st.slider("MBA / PG %", 40.0, 100.0, 65.0, 0.5)
                internships_count = st.number_input("Internships / WorkEx Count", min_value=0, max_value=10, value=1)
            with f4:
                branch = st.selectbox("Branch", ["Computer Science", "Commerce & Management", "Other Streams"])
                specialisation = st.selectbox("Specialisation", ["Mkt&Fin", "Mkt&HR"])

            submitted = st.form_submit_button("Run Placement Prediction", type="primary")

        if submitted:
            pred = predict_single_student(
                model_info["pipeline"],
                {
                    "cgpa": cgpa,
                    "tenth_pct": tenth_pct,
                    "twelfth_pct": twelfth_pct,
                    "etest_pct": etest_pct,
                    "mba_pct": mba_pct,
                    "internships_count": internships_count,
                    "branch": branch,
                    "specialisation": specialisation,
                },
            )
            r1, r2, r3 = st.columns(3)
            with r1:
                accent = "#10B981" if pred["prediction"] == "Placed" else "#F59E0B"
                _render_kpi_card("Predicted Outcome", pred["prediction"], f"{branch} • {specialisation}", accent)
            with r2:
                _render_kpi_card("Placement Probability", f"{pred['probability_placed']:.1f}%", "Likelihood of offer", "#38BDF8")
            with r3:
                _render_kpi_card("Unplaced Probability", f"{pred['probability_unplaced']:.1f}%", "Risk score", "#94A3B8")


def _render_ai_analyst_tab() -> None:
    _render_hero(
        "Guarded Natural-Language SQL",
        "AI Placement Analyst",
        "Ask plain-English questions; guarded read-only SQL runs strictly against the read-only engine.",
        "Read-Only SQL Guardrail",
    )

    sample_questions = [
        "Who got the highest package?",
        "How many students got placed?",
        "Show the top 10 skills among placed students",
        "Compare placement rates across CGPA bands",
        "Which branch has the highest placement rate?",
    ]
    cols = st.columns(len(sample_questions))
    for i, sq in enumerate(sample_questions):
        if cols[i].button(sq, width="stretch"):
            st.session_state["ai_question_input"] = sq
            st.session_state["run_ai_now"] = True

    with st.container(border=True):
        with st.form("ai_analyst_form"):
            question = st.text_input(
                "Ask a placement analytics question:",
                key="ai_question_input",
                placeholder="e.g., Who got the highest package? or List unplaced students with CGPA above 8",
            )
            submitted = st.form_submit_button("Run AI Analyst", type="primary")

    should_run = submitted or st.session_state.pop("run_ai_now", False)
    if should_run and question.strip():
        with st.spinner("Generating guarded read-only SQL and querying database..."):
            res = run_ai_analyst(question)

        if not res["ok"]:
            st.error(res["error"])
            if res.get("sql"):
                st.code(res["sql"], language="sql")
            return

        df = res["df"]
        if df.empty:
            st.info("Query executed safely and returned 0 rows.")
            return

        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]
        if num_cols and cat_cols:
            with st.container(border=True):
                chart_df = df.copy()
                preferred_x = ["student_name", "branch", "skill_name", "cgpa_band", "experience_group", "company_name", "specialisation", "placement_status"]
                preferred_y = ["salary_lpa", "avg_salary_lpa", "max_salary_lpa", "placement_rate_pct", "placed_students", "hires_count", "student_count"]
                x_col = next((c for c in preferred_x if c in cat_cols), cat_cols[0])
                y_col = next((c for c in preferred_y if c in num_cols), num_cols[0])

                # Prevent Plotly from stacking bars when different students share the same name
                if x_col == "student_name" and "reg_no" in chart_df.columns:
                    chart_df["student"] = (
                        chart_df["student_name"].astype(str) + " (" + chart_df["reg_no"].astype(str) + ")"
                    )
                    x_col = "student"
                elif chart_df[x_col].duplicated().any():
                    chart_df[x_col] = [
                        f"{val} (#{idx + 1})" for idx, val in enumerate(chart_df[x_col].astype(str))
                    ]

                fig = px.bar(
                    chart_df,
                    x=x_col,
                    y=y_col,
                    text=y_col,
                    hover_data=[c for c in df.columns if c not in (x_col, y_col)],
                    title=f"{y_col} by {x_col}",
                    color_discrete_sequence=["#38BDF8"],
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis={"categoryorder": "trace"})
                st.plotly_chart(_style_plotly(fig), width="stretch")

        st.dataframe(df, width="stretch", hide_index=True)
        with st.expander("Executed Read-Only SQL"):
            st.caption(res.get("source_note", ""))
            st.code(res["sql"], language="sql")


def main() -> None:
    _inject_custom_css()
    active_page = _render_sidebar()

    if active_page == "Upload Data":
        _render_upload_tab()
    elif active_page == "Student Search":
        _render_search_tab()
    elif active_page == "SQL Factor Analytics":
        _render_analytics_tab()
    elif active_page == "Placement Prediction (ML)":
        _render_ml_tab()
    elif active_page == "AI Analyst":
        _render_ai_analyst_tab()


if __name__ == "__main__":
    main()
