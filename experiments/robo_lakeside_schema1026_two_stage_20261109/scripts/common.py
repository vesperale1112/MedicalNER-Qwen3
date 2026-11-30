"""Locations and immutable-source helpers for the repository two-stage run."""
import hashlib
import json
from pathlib import Path
import sys
import re

RUN = Path(__file__).resolve().parents[1]
OLD = RUN.parent / "robo_lakeside_schema1026_who_articles_20261109"
AGENT = RUN / "implementation/agent"
sys.path.insert(0, str(AGENT))


def sha(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def graph(row):
    response = row["messages"][-1]["content"].strip()
    return json.loads(response.split("<output>", 1)[1].split("</output>", 1)[0])


def source_text(row):
    """Keep original input bytes, adding only decoded metadata already supplied."""
    user = row["messages"][1]["content"]
    marker = "Canonical WHO metadata:\n" if "\n\nSource text:\n" in user else "Bibliographic metadata:\n"
    delimiter = "\n\nSource text:\n" if marker.startswith("Canonical") else "\n\nAbstract:\n"
    metadata = json.loads(user.split(delimiter, 1)[0].split(marker, 1)[1])
    additions = [f"{key}: {value}" for key, value in metadata.items() if isinstance(value, str) and value and value not in user]
    text = user + (("\n\nVerbatim decoded fields from the supplied input metadata:\n" + "\n".join(additions)) if additions else "")
    # ClinicalTrials section headings were concatenated to their first word in
    # the source export. Restore only this explicit layout boundary; no clinical
    # word or target is changed, and the original user remains in the artifact.
    return re.sub(r"(Brief Summary|Detailed Description)(?=[A-Z])", r"\1\n", text)
