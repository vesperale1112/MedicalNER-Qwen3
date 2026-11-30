#!/usr/bin/env python3
"""Copy three article inputs into the bundle layout and write their SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kg_lora.article_extraction import DEFAULT_SOURCE, iter_records  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_inputs(articles: Path, screening: Path, rescreen: Path, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"import_date": datetime.now(timezone.utc).date().isoformat(),
                "files": [], "merge_with_existing_data": False}
    indices = []
    for original, name in [(screening, "gpt56_luna_article_screening.json"),
                           (rescreen, "treatment_article_rescreen.json"), (articles, "articles.json")]:
        original = original.expanduser().resolve(strict=True)
        digest = sha256(original)
        target = destination / name
        if target.exists() and sha256(target) != digest:
            raise ValueError(f"destination already contains different input: {target}")
        if not target.exists():
            shutil.copy2(original, target)
        if sha256(target) != digest:
            raise ValueError(f"copied file checksum mismatch: {target}")
        seen, total = set(), 0
        for record in iter_records(target):
            index = record.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index in seen:
                raise ValueError(f"invalid or duplicate index in {target}: {index}")
            seen.add(index)
            total += 1
        entry = {"filename": name, "source_path": str(original), "path": str(target.resolve()),
                 "bytes": target.stat().st_size, "sha256": digest, "records": total,
                 "unique_indices": len(seen)}
        if name == "articles.json":
            manifest["articles"] = entry
            article_indices = seen
        else:
            manifest["files"].append(entry)
            indices.append(seen)
    wanted = indices[0] | indices[1]
    if wanted - article_indices:
        raise ValueError("some screening indices have no matching article record")
    manifest["union_indices"] = len(wanted)
    manifest["overlap_indices"] = len(indices[0] & indices[1])
    (destination / "import_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--rescreen", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    manifest = import_inputs(args.articles, args.screening, args.rescreen, args.destination)
    print(json.dumps({"destination": str(args.destination), "article_records": manifest["articles"]["records"],
                      "screening_union": manifest["union_indices"], "checksums_verified": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
