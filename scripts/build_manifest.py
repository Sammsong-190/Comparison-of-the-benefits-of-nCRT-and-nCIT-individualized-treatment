from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from escc_ai.labels import build_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--cutoff", default="2021-12-31")
    parser.add_argument("--adjudications", help="Local signed CSV: patient_id,final_ypT_stage,final_ypN_stage,pathology_review_id")
    args = parser.parse_args()
    rows = build_manifest(args.labels_csv, args.image_dir, args.cutoff, args.adjudications)
    missing = [f"{row['patient_id']} ({key})" for row in rows for key in ('image_file', 'seg_file')
               if not Path(row[key]).is_file()]
    if missing:
        raise FileNotFoundError('Missing NRRD files: ' + ', '.join(missing))
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["cache_file"] = str(cache_dir / f"{row['patient_id']}.pt")
    write_manifest(rows, args.output)
    counts = {}
    for row in rows:
        key = (row["split"], row["ypT0N0"])
        counts[key] = counts.get(key, 0) + 1
    print(f"wrote {len(rows)} patients to {args.output}")
    for key in sorted(counts):
        print(key, counts[key])


if __name__ == "__main__":
    main()
