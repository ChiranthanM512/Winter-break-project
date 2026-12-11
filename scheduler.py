"""APScheduler background job for daily spreadsheet ingestion and archiving."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import shutil
import time
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from ingestion_agent import ingest_file_to_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("placement_scheduler")

BASE_DIR = Path(__file__).resolve().parent
INCOMING_DIR = BASE_DIR / "incoming_uploads"
ARCHIVE_DIR = BASE_DIR / "archive"
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def ensure_directories() -> None:
    """Create incoming_uploads and archive directories if they do not exist."""
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)


def scan_incoming_uploads() -> list[dict[str, Any]]:
    """Scan incoming_uploads/, ingest each spreadsheet atomically, and archive it."""
    ensure_directories()
    summaries: list[dict[str, Any]] = []

    files = sorted(
        p for p in INCOMING_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for file_path in files:
        logger.info("Processing scheduled upload: %s", file_path.name)
        try:
            with file_path.open("rb") as fh:
                result = ingest_file_to_db(fh, filename=file_path.name)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_target = ARCHIVE_DIR / f"{timestamp}_{file_path.name}"
            shutil.move(str(file_path), str(archive_target))
            result["archived_to"] = str(archive_target)
            summaries.append(result)
            logger.info(
                "Ingested %s (%s rows processed, %s flagged) -> archived to %s",
                file_path.name,
                result.get("rows_processed", 0),
                result.get("rows_flagged", 0),
                archive_target.name,
            )
        except Exception as exc:
            logger.exception("Failed to process %s: %s", file_path.name, exc)
            summaries.append(
                {
                    "filename": file_path.name,
                    "status": "Error",
                    "error": str(exc),
                }
            )
    return summaries


def start_scheduler(run_immediately: bool = False) -> BackgroundScheduler:
    """Start the daily APScheduler background job."""
    ensure_directories()
    if run_immediately:
        scan_incoming_uploads()

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        scan_incoming_uploads,
        trigger=IntervalTrigger(hours=24),
        id="daily_placement_upload_scan",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("APScheduler started: scanning %s daily.", INCOMING_DIR)
    return scheduler


if __name__ == "__main__":
    sched = start_scheduler(run_immediately=True)
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        sched.shutdown()
        logger.info("APScheduler stopped.")
