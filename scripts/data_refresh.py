#!/usr/bin/env python3
"""Generate a lightweight data snapshot used by CI data-refresh checks."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "artifacts" / "data_snapshot.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_csv(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = sum(1 for _ in reader)

    return {
        "file": path.name,
        "rows": rows,
        "columns": len(header),
        "sha256": sha256(path),
    }


def main() -> None:
    train_path = ROOT / "train.csv"
    test_path = ROOT / "test.csv"

    snapshot = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            summarize_csv(train_path),
            summarize_csv(test_path),
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote snapshot to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
