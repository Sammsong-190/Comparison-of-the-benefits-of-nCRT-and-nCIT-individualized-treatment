from __future__ import annotations

import csv
import datetime as dt
import re
from pathlib import Path


def _text(row: dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def _first_text(row: dict[str, str], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = _text(row, key)
        if value:
            return value
    return ""


def _contains_text(row: dict[str, str], token: str) -> str:
    token = token.casefold()
    for key, value in row.items():
        if token in key.casefold() and (value or "").strip():
            return (value or "").strip()
    return ""


def _int(row: dict[str, str], key: str) -> int | None:
    value = _text(row, key)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _stage(row: dict[str, str], keys: tuple[str, ...]) -> int | None:
    value = _first_text(row, keys)
    if not value:
        return None
    match = re.search(r"([0-4])", value)
    return int(match.group(1)) if match else None


def _date(row: dict[str, str], key: str) -> dt.date | None:
    value = _text(row, key)
    try:
        return dt.date.fromisoformat(value[:10])
    except ValueError:
        return None


def _date_from_keys(row: dict[str, str], keys: tuple[str, ...]) -> dt.date | None:
    for key in keys:
        value = _text(row, key)
        if not value:
            continue
        try:
            return dt.date.fromisoformat(value[:10])
        except ValueError:
            continue
    return None


def _r0(row: dict[str, str]) -> int | None:
    value = _first_text(row, ("R0_resection", "R0", "手术切缘（R0/R1）")).upper()
    if value == "R0":
        return 1
    if value in {"NO", "R1", "R2"}:
        return 0
    margin = _text(row, "手术切缘（R0/R1）").upper()
    if margin.startswith("R0"):
        return 1
    if margin.startswith("R1") or margin.startswith("R2"):
        return 0
    return None


def _normalized(value: str) -> str:
    return re.sub(r"\s+", "", value).upper()


def _has_cap_t0_conflict(cap: str, yp_t: int | None) -> int:
    if not cap or yp_t is None:
        return 0
    cap_is_zero = bool(re.match(r"^(?:CAP)?\s*0(?:\.0)?(?:\D|$)", cap.upper()))
    return int(cap_is_zero != (yp_t == 0))


def build_manifest(labels_csv: str | Path, image_dir: str | Path, cutoff: str) -> list[dict[str, str]]:
    cutoff_date = dt.date.fromisoformat(cutoff)
    image_dir = Path(image_dir)
    rows: list[dict[str, str]] = []
    with Path(labels_csv).open(encoding="utf-8-sig", newline="") as handle:
        for source_row_number, source in enumerate(csv.DictReader(handle), start=2):
            patient_id = _first_text(source, ("脱敏ID", "patient_id", "ID", "病例号")).zfill(3)
            if not patient_id or patient_id == "000":
                raise ValueError(f"Missing patient identifier at source row {source_row_number}")
            start_date = _date_from_keys(source, ("新辅助治疗开始时间", "treatment_start", "治疗开始时间"))
            yp_t = _stage(source, ("ypT_stage", "ypT", "ypT分期", "术后T分期"))
            yp_n = _stage(source, ("ypN_stage", "ypN", "ypN分期", "术后N分期"))
            c_n = _stage(source, ("cN", "cN_stage", "临床N分期"))
            c_m = _stage(source, ("cM", "cM_stage", "临床M分期"))
            cap_trg = _first_text(source, ("病例退缩分级（CAP）", "CAP_TRG", "CAP", "TRG"))
            be = _contains_text(source, "BE")
            bi = _contains_text(source, "BI")
            bl = _contains_text(source, "BL")
            be_bi_bl = [_normalized(value) for value in (be, bi, bl) if value]
            be_bi_bl_conflict = int(len(be_bi_bl) >= 2 and len(set(be_bi_bl)) > 1)
            cap_yp_t0_conflict = _has_cap_t0_conflict(cap_trg, yp_t)
            pattern = ""
            if yp_t is not None and yp_n is not None:
                pattern = (
                    "ypT0N0" if yp_t == 0 and yp_n == 0 else
                    "ypT0N+" if yp_t == 0 else
                    "ypT+N0" if yp_n == 0 else
                    "ypT+N+"
                )
            split = ""
            if start_date:
                split = "development" if start_date <= cutoff_date else "time_validation"
            row = {
                "source_row_number": str(source_row_number),
                "patient_id": patient_id,
                "image_file": str(image_dir / f"{patient_id}_img.nrrd"),
                "seg_file": str(image_dir / f"{patient_id}_seg.nrrd"),
                "historical_group": _first_text(source, ("group", "historical_group")),
                "treatment_start": start_date.isoformat() if start_date else "",
                "split": split,
                "ypT_stage": "" if yp_t is None else str(yp_t),
                "ypN_stage": "" if yp_n is None else str(yp_n),
                "regression_pattern": pattern,
                "ypT0N0": "" if yp_t is None or yp_n is None else str(int(yp_t == 0 and yp_n == 0)),
                "ypT0": "" if yp_t is None else str(int(yp_t == 0)),
                "ypN0": "" if yp_n is None else str(int(yp_n == 0)),
                "cN": "" if c_n is None else str(c_n),
                "cM": "" if c_m is None else str(c_m),
                "cM1": str(int(c_m == 1)) if c_m is not None else "",
                "primary_eligible": str(int(c_m != 1)) if c_m is not None else "",
                "R0": "" if _r0(source) is None else str(_r0(source)),
                "OS_status": _first_text(source, ("OS_status", "OS_status_event", "OS结局")),
                "OS_days": _first_text(source, ("OS", "OS_days", "OS时间")),
                "PFS_status": _first_text(source, ("PFS_status", "PFS_status_event", "PFS结局")),
                "PFS_days": _first_text(source, ("PFS", "PFS_days", "PFS时间")),
                "CAP_TRG": cap_trg,
                "BE_raw": be,
                "BI_raw": bi,
                "BL_raw": bl,
                "BE_BI_BL_conflict": str(be_bi_bl_conflict),
                "CAP_ypT0_conflict": str(cap_yp_t0_conflict),
                "label_review_required": str(int(be_bi_bl_conflict or cap_yp_t0_conflict)),
            }
            rows.append(row)
    return rows


def write_manifest(rows: list[dict[str, str]], output: str | Path) -> None:
    if not rows:
        raise ValueError("No rows were generated")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
