"""Download official Qwen/Qwen3.5-9B weights into models/Qwen3.5-9B with status receipt."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

os.environ.setdefault("MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS", "8")
os.environ.setdefault("MODELSCOPE_DOWNLOAD_PART_SIZE_MB", "64")

ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = ROOT / "models/Qwen3.5-9B"
STATUS_PATH = ROOT / "logs/download_qwen35_9b.status.json"
MODEL_ID = "Qwen/Qwen3.5-9B"


def write_status(state: str, **extra) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(
        json.dumps(
            {"state": state, "model": MODEL_ID, "time": datetime.now(timezone.utc).isoformat(), **extra},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    from modelscope.hub.snapshot_download import snapshot_download

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    write_status("running", target_dir=str(TARGET_DIR), source="ModelScope official Qwen/Qwen3.5-9B")
    try:
        model_path = snapshot_download(MODEL_ID, local_dir=str(TARGET_DIR), max_workers=6)
        shards = sorted(p.name for p in TARGET_DIR.glob("*.safetensors"))
        total_bytes = sum(p.stat().st_size for p in TARGET_DIR.rglob("*") if p.is_file())
        write_status("complete", model_path=model_path, safetensors_shards=len(shards), total_bytes=total_bytes)
        print(f"DOWNLOAD_COMPLETE {model_path} shards={len(shards)} bytes={total_bytes}", flush=True)
    except Exception as exc:
        write_status("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
