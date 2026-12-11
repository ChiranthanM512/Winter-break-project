"""Unstructured-to-Structured NLP Extraction Pipeline (.pdf, .docx, .txt, pasted text)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import pandas as pd

from ingestion_agent import (
    BRANCH_MAP,
    EMAIL_RE,
    PHONE_RE,
    assign_domain_skills,
    generate_deterministic_name,
)

load_dotenv()

HF_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

SKILL_LEXICON = [
    "Python", "Java", "C++", "C#", "C", "SQL", "PostgreSQL", "MySQL", "MongoDB",
    "JavaScript", "TypeScript", "React", "Angular", "Node.js", "Django", "Flask",
    "FastAPI", "Spring Boot", "Machine Learning", "Deep Learning", "NLP",
    "Data Analysis", "Data Science", "Pandas", "NumPy", "Scikit-learn",
    "TensorFlow", "PyTorch", "Power BI", "Tableau", "Excel", "HTML", "CSS",
    "AWS", "Azure", "Docker", "Kubernetes", "Git", "Linux", "Embedded C",
    "MATLAB", "AutoCAD", "SolidWorks", "Financial Modeling", "Communication",
]

USN_RE = re.compile(
    r"\b(?:[0-9]{4}[A-Z]{2,5}[0-9]{3,5}|[0-9][A-Z]{2}[0-9]{2}[A-Z]{2,4}[0-9]{2,4}|KAG_[0-9]{3,5}|REG_[0-9]{3,5}|[A-Z]{2,5}[0-9]{4,8})\b",
    re.IGNORECASE,
)
CGPA_RE = re.compile(r"(?:cgpa|gpa)\s*[:\-]?\s*([0-9](?:\.[0-9]{1,2})?|10(?:\.0{1,2})?)", re.IGNORECASE)
LPA_RE = re.compile(r"([0-9]+(?:\.[0-9]{1,2})?)\s*(?:lpa|lakhs?\s*per\s*annum)", re.IGNORECASE)
INTERN_RE = re.compile(r"([0-9]+)\s*internships?", re.IGNORECASE)


def extract_raw_text(file_obj: Any, filename: str) -> str:
    """Extract plain text from .pdf, .docx, or .txt files."""
    lower_name = (filename or "").lower()
    raw_bytes = file_obj.read() if hasattr(file_obj, "read") else open(file_obj, "rb").read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    if lower_name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if lower_name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(raw_bytes))
        chunks: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    chunks.append(row_txt)
        return "\n".join(chunks).strip()

    return raw_bytes.decode("utf-8", errors="ignore").strip()


def _mask_contact_pii(text: str) -> str:
    """Mask email addresses and phone numbers locally before sending text to Hugging Face."""
    scrubbed = EMAIL_RE.sub("<EMAIL_MASKED>", text)
    scrubbed = PHONE_RE.sub("<PHONE_MASKED>", scrubbed)
    return scrubbed


def _detect_branch(text: str) -> str:
    low = text.lower()
    patterns = [
        (r"\b(?:cse|computer science|sci&tech)\b", "Computer Science"),
        (r"\b(?:ise|information science)\b", "Information Science"),
        (r"\b(?:it|information technology)\b", "Information Technology"),
        (r"\b(?:ece|electronics)\b", "Electronics & Communication"),
        (r"\b(?:eee|electrical)\b", "Electrical & Electronics"),
        (r"\b(?:mech|mechanical)\b", "Mechanical Engineering"),
        (r"\b(?:civil)\b", "Civil Engineering"),
        (r"\b(?:comm&mgmt|commerce|management|mba)\b", "Commerce & Management"),
    ]
    for pat, label in patterns:
        if re.search(pat, low):
            return label
    return "Computer Science"


def _detect_skills(text: str) -> list[str]:
    found: list[str] = []
    for skill in SKILL_LEXICON:
        escaped = re.escape(skill)
        if re.search(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", text, re.IGNORECASE):
            found.append(skill)
    return found


def _extract_name_near_usn(segment: str, usn: str, seed_idx: int) -> str:
    # Look for "Name: Rahul Sharma"
    name_label = re.search(r"(?:student\s*name|candidate\s*name|name)\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})", segment)
    if name_label:
        return name_label.group(1).strip()

    # Look for "Rahul Sharma (1RV23CS045"
    before_usn = re.search(rf"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{1,2}})\s*[\(\[\-,]\s*{re.escape(usn)}", segment)
    if before_usn:
        return before_usn.group(1).strip()

    return generate_deterministic_name(f"NLP_{seed_idx}_{usn}")


def regex_nlp_fallback(raw_text: str) -> list[dict[str, Any]]:
    """Offline rule-based NER + lexicon extractor for placement emails, notices, and resumes."""
    global_lpa_match = LPA_RE.search(raw_text)
    global_lpa = float(global_lpa_match.group(1)) if global_lpa_match else None

    global_company = None
    comp_match = re.search(
        r"(?:company|recruiter|organization)\s*[:\-]\s*([^\r\n]+)|\b([A-Z][A-Za-z0-9&]+)\s+(?:has\s+)?(?:selected|hired|shortlisted|offered)\b",
        raw_text,
        re.IGNORECASE,
    )
    if comp_match:
        global_company = (comp_match.group(1) or comp_match.group(2) or "").strip(" .,-")

    global_role = None
    role_match = re.search(
        r"(?:role|designation|position)\s*[:\-]\s*([^\r\n]+)|\bas\s+([A-Z][A-Za-z0-9 /&]+?)\s+(?:at|with|for)\b",
        raw_text,
        re.IGNORECASE,
    )
    if role_match:
        global_role = (role_match.group(1) or role_match.group(2) or "").strip(" .,-")

    usn_matches = list(USN_RE.finditer(raw_text))
    records: list[dict[str, Any]] = []

    if usn_matches:
        for idx, m in enumerate(usn_matches):
            usn = m.group(0).upper()
            prefix_slice = raw_text[max(0, m.start() - 80):m.start()]
            num_bullet = list(re.finditer(r"(?:^|\n)\s*\d+[\.\)]\s+", prefix_slice))
            if num_bullet:
                start = max(0, m.start() - 80) + num_bullet[-1].start()
            else:
                prev_nl = raw_text.rfind("\n", 0, m.start())
                start = prev_nl + 1 if prev_nl != -1 else max(0, m.start() - 45)

            if idx + 1 < len(usn_matches):
                next_prefix = raw_text[max(m.end(), usn_matches[idx + 1].start() - 80):usn_matches[idx + 1].start()]
                next_bullet = list(re.finditer(r"(?:^|\n)\s*\d+[\.\)]\s+", next_prefix))
                if next_bullet:
                    end = max(m.end(), usn_matches[idx + 1].start() - 80) + next_bullet[-1].start()
                else:
                    next_nl = raw_text.rfind("\n", m.end(), usn_matches[idx + 1].start())
                    end = next_nl if next_nl != -1 else usn_matches[idx + 1].start()
            else:
                end = len(raw_text)

            segment = re.sub(r"\s+", " ", raw_text[start:end]).strip()

            cgpa_m = CGPA_RE.search(segment)
            cgpa = float(cgpa_m.group(1)) if cgpa_m else None

            tenth_m = re.search(r"10th\s*[:\-]?\s*([0-9]{2}(?:\.[0-9]{1,2})?)%?", segment, re.IGNORECASE)
            twelfth_m = re.search(r"12th\s*[:\-]?\s*([0-9]{2}(?:\.[0-9]{1,2})?)%?", segment, re.IGNORECASE)

            lpa_m = LPA_RE.search(segment)
            salary_lpa = float(lpa_m.group(1)) if lpa_m else global_lpa

            intern_m = INTERN_RE.search(segment)
            internships = int(intern_m.group(1)) if intern_m else (1 if "internship" in segment.lower() else 0)

            branch = _detect_branch(segment)
            skills = _detect_skills(segment) or assign_domain_skills(branch)
            student_name = _extract_name_near_usn(segment, usn, idx + 1)

            seg_comp_m = re.search(
                r"(?:selected by|hired by|recruited by|offer from|company\s*[:\-])\s*([A-Z][A-Za-z0-9 &.-]+?)(?:\s+(?:as|for|at|with|offering)\b|[.,;])",
                segment,
            )
            seg_company = seg_comp_m.group(1).strip(" .,-") if seg_comp_m else global_company

            seg_role_m = re.search(
                r"(?:as a|as an|as|for the)\s+([A-Z][A-Za-z0-9 /&()-]+?)(?:\s+(?:position|role|at|with|offering)\b|[.,;])",
                segment,
            )
            seg_role = seg_role_m.group(1).strip(" .,-") if seg_role_m else global_role

            seg_low = segment.lower()
            is_unplaced = any(k in seg_low for k in ("unplaced", "not placed", "rejected", "pending"))
            status = (
                "Unplaced"
                if is_unplaced
                else ("Placed" if (lpa_m or seg_comp_m or global_lpa or global_company or "selected" in seg_low) else "Unplaced")
            )

            records.append(
                {
                    "reg_no": usn,
                    "student_name": student_name,
                    "branch": branch,
                    "cgpa": cgpa,
                    "tenth_pct": float(tenth_m.group(1)) if tenth_m else None,
                    "twelfth_pct": float(twelfth_m.group(1)) if twelfth_m else None,
                    "etest_pct": None,
                    "mba_pct": None,
                    "backlogs": 0,
                    "internships_count": internships,
                    "specialisation": None,
                    "skills": ", ".join(skills),
                    "placement_status": status,
                    "company_name": seg_company if status == "Placed" else None,
                    "job_role": seg_role if status == "Placed" else None,
                    "salary_lpa": salary_lpa if status == "Placed" else None,
                    "offer_date": None,
                }
            )
    else:
        # Single-resume fallback when no USN is present
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:6].upper()
        reg_no = f"NLP_{digest}"
        cgpa_m = CGPA_RE.search(raw_text)
        branch = _detect_branch(raw_text)
        skills = _detect_skills(raw_text) or assign_domain_skills(branch)
        student_name = _extract_name_near_usn(raw_text[:250], reg_no, 1)
        status = "Placed" if (global_lpa or global_company) else "Unplaced"
        records.append(
            {
                "reg_no": reg_no,
                "student_name": student_name,
                "branch": branch,
                "cgpa": float(cgpa_m.group(1)) if cgpa_m else None,
                "tenth_pct": None,
                "twelfth_pct": None,
                "etest_pct": None,
                "mba_pct": None,
                "backlogs": 0,
                "internships_count": 1 if "intern" in raw_text.lower() else 0,
                "specialisation": None,
                "skills": ", ".join(skills),
                "placement_status": status,
                "company_name": global_company if status == "Placed" else None,
                "job_role": global_role if status == "Placed" else None,
                "salary_lpa": global_lpa if status == "Placed" else None,
                "offer_date": None,
            }
        )

    return records


def _call_hf_nlp_extractor(masked_text: str) -> tuple[list[dict[str, Any]] | None, str]:
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        return None, "HF_TOKEN not set; extracted entities via local rule-based NLP."

    prompt = (
        "Extract all student and campus placement records from the unstructured text below.\n"
        "Return ONLY a valid JSON array of objects with these exact keys:\n"
        '["reg_no", "student_name", "branch", "cgpa", "tenth_pct", "twelfth_pct", '
        '"backlogs", "internships_count", "skills", "placement_status", "company_name", "job_role", "salary_lpa"]\n'
        "Rules:\n"
        "- Normalize branch names (e.g., CSE -> Computer Science, ECE -> Electronics & Communication).\n"
        "- Normalize cgpa to a 10-point scale and salary_lpa in LPA (numeric).\n"
        "- Format skills as a comma-separated string.\n"
        "- placement_status must be 'Placed' or 'Unplaced'.\n"
        "- Output JSON array ONLY, no markdown or explanation.\n\n"
        f"Text:\n{masked_text[:4500]}\n\nJSON:"
    )

    try:
        client = InferenceClient(model=HF_MODEL_ID, token=token, timeout=25)
        resp = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1200,
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        match = re.search(r"\[.*\]", content, re.DOTALL)
        if not match:
            return None, "HF response did not contain a JSON array; used local rule-based NLP fallback."
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, list) or not parsed:
            return None, "HF returned empty list; used local rule-based NLP fallback."
        return parsed, f"Extracted via {HF_MODEL_ID} (with local PII masking)."
    except Exception as exc:
        return None, f"HF Inference unavailable ({type(exc).__name__}); used local rule-based NLP fallback."


def extract_structured_from_text(raw_text: str) -> tuple[pd.DataFrame, str]:
    """Convert unstructured text into a normalized DataFrame ready for review and DB upsert."""
    cleaned_text = (raw_text or "").strip()
    if not cleaned_text:
        return pd.DataFrame(), "No text content found to extract."

    masked = _mask_contact_pii(cleaned_text)
    llm_rows, note = _call_hf_nlp_extractor(masked)
    rows = llm_rows if llm_rows is not None else regex_nlp_fallback(cleaned_text)

    normalized_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        reg_no = str(r.get("reg_no") or f"NLP_{idx:03d}").strip().upper()
        raw_branch = str(r.get("branch") or "Computer Science").strip()
        branch = BRANCH_MAP.get(raw_branch.lower(), raw_branch)

        cgpa_val = pd.to_numeric(r.get("cgpa"), errors="coerce")
        if pd.notna(cgpa_val) and cgpa_val > 10.0:
            cgpa_val = round(float(cgpa_val) / 10.0, 2)
        elif pd.notna(cgpa_val):
            cgpa_val = round(float(cgpa_val), 2)
        else:
            cgpa_val = None

        sal_val = pd.to_numeric(r.get("salary_lpa"), errors="coerce")
        if pd.notna(sal_val) and sal_val > 100.0:
            sal_val = round(float(sal_val) / 100000.0, 2)
        elif pd.notna(sal_val):
            sal_val = round(float(sal_val), 2)
        else:
            sal_val = None

        status_raw = str(r.get("placement_status") or "Unplaced").strip().lower()
        status = "Placed" if status_raw in ("placed", "selected", "yes", "offered") else "Unplaced"
        if status != "Placed":
            sal_val = None

        skills_val = r.get("skills")
        if isinstance(skills_val, list):
            skills_str = ", ".join(str(s).strip() for s in skills_val if str(s).strip())
        else:
            skills_str = str(skills_val or "").strip()
        if not skills_str:
            skills_str = ", ".join(assign_domain_skills(branch))

        normalized_rows.append(
            {
                "reg_no": reg_no,
                "student_name": str(r.get("student_name") or generate_deterministic_name(reg_no)).strip(),
                "branch": branch,
                "cgpa": cgpa_val,
                "tenth_pct": None if pd.isna(pd.to_numeric(r.get("tenth_pct"), errors="coerce")) else float(r["tenth_pct"]),
                "twelfth_pct": None if pd.isna(pd.to_numeric(r.get("twelfth_pct"), errors="coerce")) else float(r["twelfth_pct"]),
                "backlogs": int(pd.to_numeric(r.get("backlogs"), errors="coerce") or 0),
                "internships_count": int(pd.to_numeric(r.get("internships_count"), errors="coerce") or 0),
                "skills": skills_str,
                "placement_status": status,
                "company_name": str(r.get("company_name") or "").strip() or None,
                "job_role": str(r.get("job_role") or "").strip() or None,
                "salary_lpa": sal_val,
            }
        )

    return pd.DataFrame(normalized_rows), note


def dataframe_to_upsert_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert an edited DataFrame from st.data_editor into canonical records for db.upsert_placement_records."""
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        reg_no = str(row.get("reg_no") or "").strip().upper()
        if not reg_no or reg_no == "NAN":
            continue

        skills_raw = str(row.get("skills") or "").strip()
        skills_list = [s.strip() for s in re.split(r"[,;|]+", skills_raw) if s.strip()] if skills_raw and skills_raw.lower() != "nan" else []

        status_raw = str(row.get("placement_status") or "Unplaced").strip().lower()
        status = "Placed" if status_raw in ("placed", "selected", "yes", "1", "true") else "Unplaced"

        cgpa_num = pd.to_numeric(row.get("cgpa"), errors="coerce")
        tenth_num = pd.to_numeric(row.get("tenth_pct"), errors="coerce")
        twelfth_num = pd.to_numeric(row.get("twelfth_pct"), errors="coerce")
        sal_num = pd.to_numeric(row.get("salary_lpa"), errors="coerce")

        records.append(
            {
                "reg_no": reg_no,
                "student_name": str(row.get("student_name") or "Unknown").strip(),
                "branch": str(row.get("branch") or "Computer Science").strip(),
                "cgpa": None if pd.isna(cgpa_num) else round(float(cgpa_num), 2),
                "tenth_pct": None if pd.isna(tenth_num) else round(float(tenth_num), 2),
                "twelfth_pct": None if pd.isna(twelfth_num) else round(float(twelfth_num), 2),
                "etest_pct": None,
                "mba_pct": None,
                "backlogs": int(pd.to_numeric(row.get("backlogs"), errors="coerce") or 0),
                "internships_count": int(pd.to_numeric(row.get("internships_count"), errors="coerce") or 0),
                "specialisation": None,
                "skills": skills_list,
                "placement_status": status,
                "company_name": None if pd.isna(row.get("company_name")) or not str(row.get("company_name")).strip() else str(row["company_name"]).strip(),
                "job_role": None if pd.isna(row.get("job_role")) or not str(row.get("job_role")).strip() else str(row["job_role"]).strip(),
                "salary_lpa": None if (status != "Placed" or pd.isna(sal_num)) else round(float(sal_num), 2),
                "offer_date": None,
            }
        )
    return records
