"""LangGraph agentic ingestion pipeline with local PII masking, HF mapping, and 3-retry validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langgraph.graph import END, START, StateGraph
import pandas as pd

load_dotenv()

HF_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

CANONICAL_COLUMNS = [
    "reg_no",
    "student_name",
    "branch",
    "cgpa",
    "tenth_pct",
    "twelfth_pct",
    "etest_pct",
    "mba_pct",
    "backlogs",
    "internships_count",
    "specialisation",
    "skills",
    "placement_status",
    "company_name",
    "job_role",
    "salary_lpa",
    "offer_date",
    "gender",
]

FALLBACK_HEADER_MAP: dict[str, str] = {
    "sl_no": "reg_no",
    "slno": "reg_no",
    "serial_no": "reg_no",
    "reg_no": "reg_no",
    "regno": "reg_no",
    "registration_no": "reg_no",
    "registration_number": "reg_no",
    "usn": "reg_no",
    "roll_no": "reg_no",
    "rollno": "reg_no",
    "roll_number": "reg_no",
    "student_id": "reg_no",
    "id": "reg_no",
    "student_name": "student_name",
    "name": "student_name",
    "full_name": "student_name",
    "candidate_name": "student_name",
    "degree_t": "branch",
    "branch": "branch",
    "dept": "branch",
    "department": "branch",
    "stream": "branch",
    "discipline": "branch",
    "degree_p": "cgpa",
    "cgpa": "cgpa",
    "gpa": "cgpa",
    "degree_pct": "cgpa",
    "degree_percentage": "cgpa",
    "ssc_p": "tenth_pct",
    "tenth_pct": "tenth_pct",
    "10th_pct": "tenth_pct",
    "10th": "tenth_pct",
    "tenth": "tenth_pct",
    "hsc_p": "twelfth_pct",
    "twelfth_pct": "twelfth_pct",
    "12th_pct": "twelfth_pct",
    "12th": "twelfth_pct",
    "twelfth": "twelfth_pct",
    "etest_p": "etest_pct",
    "etest_pct": "etest_pct",
    "aptitude": "etest_pct",
    "aptitude_score": "etest_pct",
    "mba_p": "mba_pct",
    "mba_pct": "mba_pct",
    "pg_pct": "mba_pct",
    "backlogs": "backlogs",
    "active_backlogs": "backlogs",
    "arrears": "backlogs",
    "workex": "internships_count",
    "work_ex": "internships_count",
    "work_experience": "internships_count",
    "internships": "internships_count",
    "internships_count": "internships_count",
    "internship_count": "internships_count",
    "specialisation": "specialisation",
    "specialization": "specialisation",
    "skills": "skills",
    "skill_set": "skills",
    "tech_skills": "skills",
    "key_skills": "skills",
    "status": "placement_status",
    "placement_status": "placement_status",
    "placed": "placement_status",
    "result": "placement_status",
    "company": "company_name",
    "company_name": "company_name",
    "employer": "company_name",
    "recruiter": "company_name",
    "role": "job_role",
    "job_role": "job_role",
    "designation": "job_role",
    "position": "job_role",
    "salary": "salary_lpa",
    "salary_lpa": "salary_lpa",
    "ctc": "salary_lpa",
    "package": "salary_lpa",
    "ctc_lpa": "salary_lpa",
    "offer_date": "offer_date",
    "date": "offer_date",
    "gender": "gender",
}

BRANCH_MAP: dict[str, str] = {
    "sci&tech": "Computer Science",
    "sci & tech": "Computer Science",
    "cs": "Computer Science",
    "cse": "Computer Science",
    "computer science": "Computer Science",
    "computer science and engineering": "Computer Science",
    "it": "Information Technology",
    "information technology": "Information Technology",
    "ise": "Information Science",
    "ece": "Electronics & Communication",
    "eee": "Electrical & Electronics",
    "me": "Mechanical Engineering",
    "mech": "Mechanical Engineering",
    "civil": "Civil Engineering",
    "comm&mgmt": "Commerce & Management",
    "comm & mgmt": "Commerce & Management",
    "commerce & management": "Commerce & Management",
    "others": "Other Streams",
    "other": "Other Streams",
    "other streams": "Other Streams",
}

MALE_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Rohan", "Karthik", "Siddharth", "Pranav", "Nikhil",
    "Rahul", "Varun", "Harsha", "Manish", "Abhishek", "Yash", "Dev", "Kabir",
]
FEMALE_FIRST_NAMES = [
    "Diya", "Ananya", "Saanvi", "Aadhya", "Kiara", "Myra", "Pari", "Anika",
    "Navya", "Meera", "Priya", "Kavya", "Sneha", "Shreya", "Pooja", "Neha",
    "Riya", "Tanvi", "Aishwarya", "Nandini", "Divya", "Aditi", "Roshni",
]
LAST_NAMES = [
    "Sharma", "Nair", "Patel", "Reddy", "Iyer", "Verma", "Rao", "Gupta",
    "Kulkarni", "Menon", "Joshi", "Agarwal", "Bhat", "Desai", "Chopra",
    "Mehta", "Malhotra", "Pillai", "Shetty", "Banerjee", "Mishra", "Kapoor",
]

EMAIL_RE = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{5,10}\b")


class IngestionState(TypedDict):
    raw_rows: list[dict[str, Any]]
    headers: list[str]
    masked_sample: list[dict[str, Any]]
    header_mapping: dict[str, str]
    normalized_records: list[dict[str, Any]]
    flagged_rows: list[dict[str, Any]]
    validation_errors: list[str]
    retry_count: int
    llm_used: bool
    mapping_notes: str
    is_kaggle_source: bool


def _clean_header(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def generate_deterministic_name(seed_key: str | int, gender: str | None = None) -> str:
    """Generate a realistic deterministic student name seeded by sl_no or reg_no."""
    digest = hashlib.sha256(str(seed_key).encode("utf-8")).hexdigest()
    first_idx = int(digest[:8], 16)
    last_idx = int(digest[8:16], 16)

    g = (gender or "").strip().lower()
    if g in ("f", "female"):
        first_pool = FEMALE_FIRST_NAMES
    elif g in ("m", "male"):
        first_pool = MALE_FIRST_NAMES
    else:
        combined = MALE_FIRST_NAMES + FEMALE_FIRST_NAMES
        first_pool = combined

    first_name = first_pool[first_idx % len(first_pool)]
    last_name = LAST_NAMES[last_idx % len(LAST_NAMES)]
    return f"{first_name} {last_name}"


def assign_domain_skills(branch: str, specialisation: str | None = None) -> list[str]:
    """Assign realistic domain skill tags when raw Kaggle rows lack a skills column."""
    b_low = (branch or "").lower()
    s_low = (specialisation or "").lower()

    if "computer" in b_low or "sci" in b_low or "information" in b_low:
        base = ["Python", "SQL", "Data Analysis"]
        if "fin" in s_low:
            return base + ["Tableau", "Business Intelligence"]
        return base + ["Communication", "Git"]
    if "comm" in b_low or "mgmt" in b_low or "management" in b_low:
        base = ["Excel", "Financial Modeling", "Communication"]
        if "fin" in s_low:
            return base + ["Corporate Finance", "Accounting"]
        return base + ["CRM", "Marketing Analytics"]
    if "electron" in b_low or "electr" in b_low:
        return ["Embedded C", "MATLAB", "Python", "SQL"]
    if "mech" in b_low:
        return ["AutoCAD", "SolidWorks", "Excel", "Project Management"]
    return ["Communication", "Excel", "Problem Solving", "Presentation"]


def mask_pii_in_sample(rows: list[dict[str, Any]], headers: list[str]) -> list[dict[str, Any]]:
    """Replace names, RegNos, emails, and phone numbers with dummy tokens before LLM inspection."""
    masked_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:5], start=1):
        masked_row: dict[str, Any] = {}
        for h in headers:
            val = row.get(h)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                masked_row[h] = None
                continue

            val_str = str(val).strip()
            h_norm = _clean_header(h)

            if any(k in h_norm for k in ("name", "candidate")):
                masked_row[h] = f"<NAME_{idx}>"
            elif any(k in h_norm for k in ("reg", "usn", "roll", "sl_no", "slno", "student_id")):
                masked_row[h] = f"<REGNO_{idx}>"
            elif "mail" in h_norm or EMAIL_RE.search(val_str):
                masked_row[h] = f"<EMAIL_{idx}>"
            elif "phone" in h_norm or "mobile" in h_norm or "contact" in h_norm:
                masked_row[h] = f"<PHONE_{idx}>"
            else:
                scrubbed = EMAIL_RE.sub(f"<EMAIL_{idx}>", val_str)
                scrubbed = PHONE_RE.sub(f"<PHONE_{idx}>", scrubbed)
                masked_row[h] = scrubbed
        masked_rows.append(masked_row)
    return masked_rows


def _deterministic_map_headers(headers: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw_h in headers:
        norm = _clean_header(raw_h)
        if norm in FALLBACK_HEADER_MAP:
            mapping[raw_h] = FALLBACK_HEADER_MAP[norm]
        else:
            # Partial keyword heuristics for messy headers
            if any(tok in norm for tok in ("usn", "roll", "reg")):
                mapping[raw_h] = "reg_no"
            elif "name" in norm:
                mapping[raw_h] = "student_name"
            elif any(tok in norm for tok in ("dept", "branch", "stream", "degree_t")):
                mapping[raw_h] = "branch"
            elif "cgpa" in norm or "gpa" in norm:
                mapping[raw_h] = "cgpa"
            elif "skill" in norm:
                mapping[raw_h] = "skills"
            elif any(tok in norm for tok in ("ctc", "salary", "package", "lpa")):
                mapping[raw_h] = "salary_lpa"
            elif any(tok in norm for tok in ("intern", "workex", "exp")):
                mapping[raw_h] = "internships_count"
            elif "status" in norm or "placed" in norm:
                mapping[raw_h] = "placement_status"
            elif "company" in norm or "recruiter" in norm:
                mapping[raw_h] = "company_name"
            elif "role" in norm or "designation" in norm:
                mapping[raw_h] = "job_role"
    return mapping


def _call_hf_header_mapper(
    headers: list[str], masked_sample: list[dict[str, Any]]
) -> tuple[dict[str, str] | None, str]:
    """Use Qwen2.5-Coder-32B-Instruct via free HF Inference API on PII-masked sample."""
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        return None, "HF_TOKEN not set; used deterministic local header dictionary."

    prompt = (
        "You are a data-engineering schema mapper. Map the messy spreadsheet column headers "
        f"into these canonical target columns ONLY: {CANONICAL_COLUMNS}.\n"
        "Return strictly valid JSON object mapping raw_header -> canonical_column (omit unmapped columns).\n"
        f"Raw Headers: {json.dumps(headers)}\n"
        f"PII-Masked Sample Rows: {json.dumps(masked_sample, default=str)}\n"
        "JSON:"
    )

    try:
        client = InferenceClient(model=HF_MODEL_ID, token=token, timeout=20)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.0,
        )
        content = response.choices[0].message.content or ""
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return None, "HF response lacked JSON; fell back to local header dictionary."
        parsed = json.loads(match.group(0))
        valid_map = {
            k: v for k, v in parsed.items() if k in headers and v in CANONICAL_COLUMNS
        }
        if not valid_map:
            return None, "HF mapping was empty; fell back to local header dictionary."
        return valid_map, f"Mapped via {HF_MODEL_ID} with PII-masked preview."
    except Exception as exc:
        return None, f"HF Inference unavailable ({type(exc).__name__}); used local fallback."


def _parse_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null", "na", "n/a", "-"):
        return None
    s = re.sub(r"[^0-9.-]", "", s)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(val: Any, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    s = str(val).strip().lower()
    if s in ("yes", "y", "true"):
        return 1
    if s in ("no", "n", "false", "", "nan", "none"):
        return 0
    f = _parse_float(s)
    return max(0, int(round(f))) if f is not None else default


def _normalize_branch(raw_branch: Any) -> str:
    if raw_branch is None or (isinstance(raw_branch, float) and pd.isna(raw_branch)):
        return "Other Streams"
    s = str(raw_branch).strip()
    if not s:
        return "Other Streams"
    return BRANCH_MAP.get(s.lower(), s)


def _normalize_status(raw_status: Any) -> str:
    if raw_status is None or (isinstance(raw_status, float) and pd.isna(raw_status)):
        return "Unplaced"
    s = str(raw_status).strip().lower()
    if s in ("placed", "selected", "offer", "offered", "yes", "1", "true"):
        return "Placed"
    return "Unplaced"


def _parse_skills(raw_skills: Any, branch: str, specialisation: str | None) -> list[str]:
    if raw_skills is not None and not (isinstance(raw_skills, float) and pd.isna(raw_skills)):
        s = str(raw_skills).strip()
        if s and s.lower() not in ("nan", "none", "null", "n/a"):
            parts = [p.strip() for p in re.split(r"[,;|]+", s) if p.strip()]
            if parts:
                # Preserve order, deduplicate case-insensitively
                seen: set[str] = set()
                unique: list[str] = []
                for p in parts:
                    key = p.lower()
                    if key not in seen:
                        seen.add(key)
                        unique.append(p)
                return unique
    return assign_domain_skills(branch, specialisation)


def _mask_pii_node(state: IngestionState) -> dict[str, Any]:
    masked = mask_pii_in_sample(state["raw_rows"], state["headers"])
    return {"masked_sample": masked}


def _map_headers_node(state: IngestionState) -> dict[str, Any]:
    headers = state["headers"]
    clean_headers = {_clean_header(h) for h in headers}
    is_kaggle = {"sl_no", "degree_t", "degree_p", "status"}.issubset(clean_headers)

    fallback_map = _deterministic_map_headers(headers)
    llm_map, notes = _call_hf_header_mapper(headers, state["masked_sample"])

    if llm_map is not None:
        merged = {**fallback_map, **llm_map}
        llm_used = True
    else:
        merged = fallback_map
        llm_used = False

    return {
        "header_mapping": merged,
        "llm_used": llm_used,
        "mapping_notes": notes,
        "is_kaggle_source": is_kaggle,
    }


def _normalize_data_node(state: IngestionState) -> dict[str, Any]:
    mapping = state["header_mapping"]
    is_kaggle = state["is_kaggle_source"]
    normalized_records: list[dict[str, Any]] = []

    for idx, raw_row in enumerate(state["raw_rows"], start=1):
        canonical: dict[str, Any] = {}
        for raw_col, target_col in mapping.items():
            if raw_col in raw_row and target_col not in canonical:
                canonical[target_col] = raw_row[raw_col]

        # RegNo formatting (Kaggle sl_no -> KAG_001, etc.)
        raw_reg = canonical.get("reg_no")
        if raw_reg is None or (isinstance(raw_reg, float) and pd.isna(raw_reg)) or str(raw_reg).strip() == "":
            reg_no = ""
        else:
            reg_str = str(raw_reg).strip()
            if is_kaggle or reg_str.isdigit():
                try:
                    reg_no = f"KAG_{int(float(reg_str)):03d}" if is_kaggle else reg_str
                except ValueError:
                    reg_no = reg_str
            else:
                reg_no = reg_str.upper() if len(reg_str) <= 20 else reg_str

        gender = str(canonical.get("gender") or "").strip() or None
        raw_name = canonical.get("student_name")
        if raw_name is None or (isinstance(raw_name, float) and pd.isna(raw_name)) or not str(raw_name).strip():
            seed_val = raw_reg if raw_reg is not None else idx
            student_name = generate_deterministic_name(seed_val, gender)
        else:
            student_name = str(raw_name).strip()

        branch = _normalize_branch(canonical.get("branch"))
        specialisation = str(canonical.get("specialisation") or "").strip() or None

        cgpa_val = _parse_float(canonical.get("cgpa"))
        if cgpa_val is not None and cgpa_val > 10.0:
            cgpa_val = round(cgpa_val / 10.0, 2)
        elif cgpa_val is not None:
            cgpa_val = round(cgpa_val, 2)

        tenth_pct = _parse_float(canonical.get("tenth_pct"))
        twelfth_pct = _parse_float(canonical.get("twelfth_pct"))
        etest_pct = _parse_float(canonical.get("etest_pct"))
        mba_pct = _parse_float(canonical.get("mba_pct"))
        backlogs = _parse_int(canonical.get("backlogs"), default=0)
        internships_count = _parse_int(canonical.get("internships_count"), default=0)
        skills = _parse_skills(canonical.get("skills"), branch, specialisation)

        placement_status = _normalize_status(canonical.get("placement_status"))
        salary_val = _parse_float(canonical.get("salary_lpa"))
        if placement_status != "Placed":
            salary_lpa = None
        elif salary_val is not None:
            salary_lpa = round(salary_val / 100000.0, 2) if salary_val > 100.0 else round(salary_val, 2)
        else:
            salary_lpa = None

        company_name = str(canonical.get("company_name") or "").strip() or None
        job_role = str(canonical.get("job_role") or "").strip() or None
        offer_date_raw = canonical.get("offer_date")
        offer_date = None
        if offer_date_raw is not None and not (isinstance(offer_date_raw, float) and pd.isna(offer_date_raw)):
            parsed_dt = pd.to_datetime(str(offer_date_raw), errors="coerce")
            if pd.notna(parsed_dt):
                offer_date = parsed_dt.strftime("%Y-%m-%d")

        normalized_records.append(
            {
                "_row_index": idx,
                "reg_no": reg_no,
                "student_name": student_name,
                "branch": branch,
                "cgpa": cgpa_val,
                "tenth_pct": round(tenth_pct, 2) if tenth_pct is not None else None,
                "twelfth_pct": round(twelfth_pct, 2) if twelfth_pct is not None else None,
                "etest_pct": round(etest_pct, 2) if etest_pct is not None else None,
                "mba_pct": round(mba_pct, 2) if mba_pct is not None else None,
                "backlogs": backlogs,
                "internships_count": internships_count,
                "specialisation": specialisation,
                "skills": skills,
                "placement_status": placement_status,
                "company_name": company_name,
                "job_role": job_role,
                "salary_lpa": salary_lpa,
                "offer_date": offer_date,
            }
        )

    return {"normalized_records": normalized_records}


def _validate_rows_node(state: IngestionState) -> dict[str, Any]:
    valid_records: list[dict[str, Any]] = []
    flagged_rows: list[dict[str, Any]] = []
    validation_errors: list[str] = []

    for rec in state["normalized_records"]:
        reasons: list[str] = []
        if not rec["reg_no"]:
            reasons.append("Missing reg_no / student identifier")
        if rec["cgpa"] is not None and not (0.0 <= rec["cgpa"] <= 10.0):
            reasons.append(f"CGPA out of range [0, 10]: {rec['cgpa']}")
        for pct_col in ("tenth_pct", "twelfth_pct", "etest_pct", "mba_pct"):
            val = rec[pct_col]
            if val is not None and not (0.0 <= val <= 100.0):
                reasons.append(f"{pct_col} out of range [0, 100]: {val}")
        if rec["salary_lpa"] is not None and rec["salary_lpa"] < 0:
            reasons.append(f"Negative salary_lpa: {rec['salary_lpa']}")

        if reasons:
            flagged_rows.append(
                {
                    "row_index": rec["_row_index"],
                    "reg_no": rec.get("reg_no") or "UNKNOWN",
                    "errors": "; ".join(reasons),
                }
            )
            validation_errors.append(f"Row {rec['_row_index']}: {'; '.join(reasons)}")
        else:
            clean_rec = {k: v for k, v in rec.items() if k != "_row_index"}
            valid_records.append(clean_rec)

    return {
        "normalized_records": valid_records,
        "flagged_rows": flagged_rows,
        "validation_errors": validation_errors,
    }


def _repair_mapping_node(state: IngestionState) -> dict[str, Any]:
    """Attempt deterministic header & scale repair on retry."""
    retry = state["retry_count"] + 1
    headers = state["headers"]
    updated_map = dict(state["header_mapping"])

    # If reg_no wasn't mapped, fall back to the first ID-like or first column
    if "reg_no" not in updated_map.values() and headers:
        for h in headers:
            if any(k in _clean_header(h) for k in ("id", "no", "code", "key")):
                updated_map[h] = "reg_no"
                break
        if "reg_no" not in updated_map.values():
            updated_map[headers[0]] = "reg_no"

    return {
        "retry_count": retry,
        "header_mapping": updated_map,
        "mapping_notes": f"{state['mapping_notes']} (Validation retry #{retry})",
    }


def _route_after_validation(state: IngestionState) -> str:
    if state["validation_errors"] and state["retry_count"] < 3:
        # Only retry if missing reg_no mapping or empty valid records
        if not state["normalized_records"] or "reg_no" not in state["header_mapping"].values():
            return "retry"
    return "finish"


def build_ingestion_graph():
    """Compile and return the LangGraph StateGraph for spreadsheet ingestion."""
    builder = StateGraph(IngestionState)
    builder.add_node("mask_pii", _mask_pii_node)
    builder.add_node("map_headers", _map_headers_node)
    builder.add_node("normalize_data", _normalize_data_node)
    builder.add_node("validate_rows", _validate_rows_node)
    builder.add_node("repair_mapping", _repair_mapping_node)

    builder.add_edge(START, "mask_pii")
    builder.add_edge("mask_pii", "map_headers")
    builder.add_edge("map_headers", "normalize_data")
    builder.add_edge("normalize_data", "validate_rows")
    builder.add_conditional_edges(
        "validate_rows",
        _route_after_validation,
        {"retry": "repair_mapping", "finish": END},
    )
    builder.add_edge("repair_mapping", "normalize_data")
    return builder.compile()


INGESTION_GRAPH = build_ingestion_graph()


def load_dataframe_from_file(file_obj: Any, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel file path or uploaded file-like object into a DataFrame."""
    name = (filename or getattr(file_obj, "name", "") or "").lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)
    return pd.read_csv(file_obj)


def run_ingestion_pipeline(df: pd.DataFrame) -> dict[str, Any]:
    """Execute the LangGraph ingestion pipeline on an in-memory DataFrame."""
    if df.empty:
        return {
            "records": [],
            "flagged_rows": [],
            "rows_processed": 0,
            "rows_flagged": 0,
            "header_mapping": {},
            "llm_used": False,
            "mapping_notes": "Uploaded file is empty.",
            "masked_sample": [],
        }

    headers = [str(c) for c in df.columns]
    raw_rows = df.to_dict(orient="records")

    initial_state: IngestionState = {
        "raw_rows": raw_rows,
        "headers": headers,
        "masked_sample": [],
        "header_mapping": {},
        "normalized_records": [],
        "flagged_rows": [],
        "validation_errors": [],
        "retry_count": 0,
        "llm_used": False,
        "mapping_notes": "",
        "is_kaggle_source": False,
    }

    final_state = INGESTION_GRAPH.invoke(initial_state)
    records = final_state["normalized_records"]
    flagged = final_state["flagged_rows"]

    return {
        "records": records,
        "flagged_rows": flagged,
        "rows_processed": len(records),
        "rows_flagged": len(flagged),
        "header_mapping": final_state["header_mapping"],
        "llm_used": final_state["llm_used"],
        "mapping_notes": final_state["mapping_notes"],
        "masked_sample": final_state["masked_sample"],
    }


def ingest_file_to_db(file_obj: Any, filename: str) -> dict[str, Any]:
    """Parse, clean, validate, and atomically upsert a CSV/Excel file into PostgreSQL."""
    from db import upsert_placement_records

    df = load_dataframe_from_file(file_obj, filename=filename)
    result = run_ingestion_pipeline(df)
    status = "Completed" if result["rows_flagged"] == 0 else "Completed with Flags"
    if result["rows_processed"] == 0 and result["rows_flagged"] > 0:
        status = "Failed Validation"

    db_summary = upsert_placement_records(
        records=result["records"],
        filename=Path(filename).name,
        rows_flagged=result["rows_flagged"],
        status=status,
    )
    return {**result, **db_summary}
