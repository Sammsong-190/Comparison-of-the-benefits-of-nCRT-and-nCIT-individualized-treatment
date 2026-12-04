from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from escc_ai.nrrd import require_same_grid, read_nrrd, spacing_xyz


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    args = parser.parse_args()
    results = []
    with Path(args.manifest).open(encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            result = {"patient_id": row["patient_id"], "split": row["split"], "status": "PASS", "issues": ""}
            issues = []
            image, image_header = read_nrrd(row["image_file"])
            mask, mask_header = read_nrrd(row["seg_file"])
            try:
                require_same_grid(image_header, mask_header)
            except ValueError:
                issues.append("geometry_mismatch")
            mask_bool = mask > 0
            voxel_volume_ml = np.prod(spacing_xyz(image_header)) / 1000.0
            volume_ml = float(mask_bool.sum() * voxel_volume_ml)
            occupied = np.flatnonzero(mask_bool.any(axis=(1, 2)))
            z_count = len(occupied)
            gap_count = int(occupied[-1] - occupied[0] + 1 - z_count) if z_count else 0
            if gap_count:
                issues.append('noncontiguous_roi')
            if any(np.any(np.take(mask_bool, [0, -1], axis=axis)) for axis in range(3)):
                issues.append('roi_touches_boundary')
            if any('inprogress' in (key + value).lower().replace(' ', '') for key, value in mask_header.items()):
                issues.append('inprogress_marker_review')
            roi_quantiles = ['', '', '']
            if z_count and 'geometry_mismatch' not in issues:
                roi_quantiles = np.quantile(image[mask_bool], [0.01, 0.50, 0.99]).tolist()
            sampled = image[::4, ::8, ::8].astype(np.float32)
            q01, q50, q99 = np.quantile(sampled, [0.01, 0.50, 0.99]).tolist()
            result.update({
                "shape": "x".join(str(value) for value in image.shape),
                "spacing_xyz": "x".join(f"{value:.4f}" for value in spacing_xyz(image_header)),
                "image_type": image_header.get("type", ""),
                "mask_volume_ml": f"{volume_ml:.3f}",
                "mask_slice_count": str(z_count),
                "unoccupied_internal_slices": gap_count,
                "roi_q01": roi_quantiles[0], "roi_q50": roi_quantiles[1], "roi_q99": roi_quantiles[2],
                "sample_q01": f"{q01:.2f}",
                "sample_q50": f"{q50:.2f}",
                "sample_q99": f"{q99:.2f}",
            })
            if volume_ml < 0.5:
                issues.append("tiny_mask")
            if volume_ml > 500:
                issues.append("large_mask")
            if z_count == 0:
                issues.append("empty_mask")
            if abs(spacing_xyz(image_header)[2] - 5.0) > 0.5:
                issues.append("unexpected_z_spacing")
            if issues:
                result["status"] = "REVIEW"
            result["issues"] = ";".join(issues)
            results.append(result)
            if index % 25 == 0 or index == 1:
                print(f"checked {index}")
    if not results:
        raise ValueError('Empty QC manifest')
    fields = list(results[0])
    with Path(args.output_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "n": len(results),
        "pass": sum(row["status"] == "PASS" for row in results),
        "review": sum(row["status"] == "REVIEW" for row in results),
        "issues": {issue: sum(issue in row["issues"].split(";") for row in results) for issue in sorted({i for row in results for i in row["issues"].split(";") if i})},
    }
    summary['hu_by_image_type'] = {}
    for image_type in sorted({row['image_type'] for row in results}):
        group = [row for row in results if row['image_type'] == image_type]
        roi_medians = [row['roi_q50'] for row in group if row['roi_q50'] != '']
        summary['hu_by_image_type'][image_type] = {
            'n': len(group), 'n_evaluable_roi': len(roi_medians),
            'median_patient_global_sample_q01': float(np.median([float(row['sample_q01']) for row in group])),
            'median_patient_roi_q50': float(np.median(roi_medians)) if roi_medians else None,
        }
    Path(args.output_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
