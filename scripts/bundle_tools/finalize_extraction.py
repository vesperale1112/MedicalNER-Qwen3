#!/usr/bin/env python3
"""Seal an inactive extraction database for the existing stopped-batch cleaner.

This command does not terminate processes. It refuses an active run lock.
Stop the extraction launcher first; then this command marks unfinished rows as
interrupted and records phase=stopped_by_user, which the cleaner requires.
"""
from __future__ import annotations

import argparse
import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kg_lora.article_extraction import DEFAULT_RUN, connect, now, report, set_meta  # noqa: E402


def finalize(run_dir: Path) -> dict:
    if not (run_dir / "state.sqlite3").is_file():
        raise FileNotFoundError(run_dir / "state.sqlite3")
    with (run_dir / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("the extraction worker is still running; stop its launcher first") from error
        db = connect(run_dir)
        interrupted = db.execute("SELECT COUNT(*) FROM articles WHERE status='running'").fetchone()[0]
        db.execute("UPDATE articles SET status='interrupted',error='finalized_without_committed_output',updated_at=? WHERE status='running'", (now(),))
        set_meta(db, "phase", "stopped_by_user")
        set_meta(db, "stopped_at", now())
        db.commit()
        result = report(db, run_dir, "all", extra={"finalized_for_cleaning": True, "interrupted_records": interrupted})
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.close()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    finalize(args.run_dir)


if __name__ == "__main__":
    main()
