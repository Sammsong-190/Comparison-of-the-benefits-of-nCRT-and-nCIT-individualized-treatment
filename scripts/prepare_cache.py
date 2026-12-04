from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from escc_ai.nrrd import read_nrrd, require_same_grid, spacing_xyz
from escc_ai.preprocess import CACHE_PROTOCOL, TARGET_SPACING_XY_MM, make_patient_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--radius-mm", type=float, default=3.0)
    parser.add_argument("--min-crop-mm", type=float, default=64.0)
    parser.add_argument("--output-size", type=int, default=224)
    parser.add_argument("--max-slices", type=int, default=16)
    parser.add_argument('--window', choices=('wide', 'soft'), default='wide')
    parser.add_argument("--target-spacing-xy-mm", type=float, default=TARGET_SPACING_XY_MM)
    args = parser.parse_args()
    rows = []
    with Path(args.manifest).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        for index, row in enumerate(reader, start=1):
            image, image_header = read_nrrd(row["image_file"])
            mask, mask_header = read_nrrd(row["seg_file"])
            require_same_grid(image_header, mask_header)
            exclusion = None
            if row.get("anatomy_exclusion_file"):
                if not row.get("anatomy_protocol", "").strip():
                    raise ValueError(f"Missing exclusion mask provenance: {row['patient_id']}")
                exclusion, exclusion_header = read_nrrd(row["anatomy_exclusion_file"])
                require_same_grid(image_header, exclusion_header)
            spacing = spacing_xyz(image_header)
            payload = make_patient_cache(
                image,
                mask,
                spacing,
                radius_mm=args.radius_mm,
                min_crop_mm=args.min_crop_mm,
                output_size=args.output_size,
                max_slices=args.max_slices,
                target_spacing_xy_mm=args.target_spacing_xy_mm,
                excluded_anatomy=exclusion,
                window=args.window,
            )
            cache_path = Path(row["cache_file"])
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            audit = payload['audit']
            audit.update({"source_grid": {key: image_header[key] for key in ('space','space origin','space directions','sizes')},
                          "anatomy_protocol": row.get('anatomy_protocol', ''),
                          "radius_mm": args.radius_mm, "min_crop_mm": args.min_crop_mm})
            payload['patient_id'] = row['patient_id']
            temporary = cache_path.with_suffix('.pt.tmp')
            torch.save(payload, temporary)
            temporary.replace(cache_path)
            row['geometry_audit'] = json.dumps(audit, ensure_ascii=False, separators=(',', ':'))
            row["n_slices"] = str(payload['x'].shape[0])
            row["spacing_x"] = f"{spacing[0]:.6f}"
            row["spacing_y"] = f"{spacing[1]:.6f}"
            row["spacing_z"] = f"{spacing[2]:.6f}"
            row["normalized_spacing_xy"] = f"{args.target_spacing_xy_mm:.6f}"
            row["cache_protocol"] = CACHE_PROTOCOL
            row['cache_settings'] = json.dumps(audit['settings'], sort_keys=True)
            rows.append(row)
            if index % 25 == 0 or index == 1:
                print(f"cached {index}")
    for field in ["n_slices", "spacing_x", "spacing_y", "spacing_z", "normalized_spacing_xy", "cache_protocol", "cache_settings", "geometry_audit"]:
        if field not in fields:
            fields.append(field)
    with Path(args.output_manifest).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} cached patients")


if __name__ == "__main__":
    main()
