from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from escc_ai.preprocess import CACHE_PROTOCOL


def cache_settings(rows: list[dict[str, str]]) -> dict:
    settings = {row.get('cache_settings', '') for row in rows}
    if len(settings) != 1 or '' in settings:
        raise ValueError('Mixed or missing cache settings. Prepare one consistent cache per run.')
    return json.loads(settings.pop())


def validate_patient_rows(rows: list[dict[str, str]], context: str) -> None:
    unresolved = []
    identifiers = set()
    for row in rows:
        identifier = row["patient_id"]
        if not identifier or identifier in identifiers:
            raise ValueError(f"Duplicate or missing patient ID: {identifier}")
        identifiers.add(identifier)
        labels = [row.get(name) for name in ("ypT0N0", "ypT0", "ypN0")]
        if (row.get("label_review_required") != "0" or not row.get("pathology_review_id", "").strip()
                or any(value not in {"0", "1"} for value in labels)
                or int(labels[0]) != int(labels[1]) * int(labels[2])):
            unresolved.append(identifier)
    if unresolved:
        raise ValueError(f"Unresolved pathology adjudication ({context}): {', '.join(unresolved)}")


def load_manifest_rows(manifest_csv: str | Path, split: str, primary_only: bool = True) -> list[dict[str, str]]:
    with Path(manifest_csv).open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("split") == split
                and (not primary_only or row.get("primary_eligible") == "1")]
    if not rows:
        raise ValueError(f"No patients found for split={split}")
    validate_patient_rows(rows, split)
    return rows


def stratified_development_split(
    rows: list[dict[str, str]],
    valid_fraction: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0.0 < valid_fraction < 1.0:
        raise ValueError("valid_fraction must be between 0 and 1")
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["ypT0N0"], []).append(row)

    rng = random.Random(seed)
    train_rows: list[dict[str, str]] = []
    valid_rows: list[dict[str, str]] = []
    for label, group in sorted(grouped.items()):
        group = list(group)
        rng.shuffle(group)
        n_valid = max(1, int(round(len(group) * valid_fraction)))
        n_valid = min(n_valid, len(group) - 1)
        valid_rows.extend(group[:n_valid])
        train_rows.extend(group[n_valid:])
    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    return train_rows, valid_rows


class PatientCacheDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path | None = None,
        split: str | None = None,
        primary_only: bool = True,
        rows: list[dict[str, str]] | None = None,
    ):
        if rows is not None:
            self.rows = list(rows)
            validate_patient_rows(self.rows, "dataset")
        elif manifest_csv is not None and split is not None:
            self.rows = load_manifest_rows(manifest_csv, split, primary_only=primary_only)
        else:
            raise ValueError("Provide either rows or both manifest_csv and split")
        if not self.rows:
            raise ValueError("Dataset is empty")
        self.settings = cache_settings(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        cache_path = Path(row["cache_file"])
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (payload.get("patient_id") != row["patient_id"] or row.get('cache_protocol') != CACHE_PROTOCOL
                or payload.get('audit', {}).get('cache_protocol') != CACHE_PROTOCOL
                or payload['audit'].get('settings') != self.settings):
            raise ValueError(f"Mismatched or legacy cache for {row['patient_id']}; rebuild using prepare_cache.py")
        yp_t0 = float(row["ypT0"])
        yp_n0 = float(row["ypN0"])
        pattern = int(2 * (1 - int(yp_t0)) + (1 - int(yp_n0)))
        return {
            "patient_id": row["patient_id"],
            "x": payload["x"],
            "ypT0N0": float(row["ypT0N0"]),
            "ypT0": yp_t0,
            "ypN0": yp_n0,
            "pattern": pattern,
        }


def collate_patients(batch: list[dict[str, object]]) -> dict[str, object]:
    max_slices = max(item["x"].shape[0] for item in batch)
    channels, height, width = batch[0]["x"].shape[1:]
    x = torch.zeros(len(batch), max_slices, channels, height, width, dtype=torch.float16)
    valid = torch.zeros(len(batch), max_slices, dtype=torch.bool)
    for index, item in enumerate(batch):
        slices = item["x"].shape[0]
        x[index, :slices] = item["x"]
        valid[index, :slices] = True
    return {
        "patient_id": [item["patient_id"] for item in batch],
        "x": x,
        "valid": valid,
        "ypT0N0": torch.tensor([item["ypT0N0"] for item in batch], dtype=torch.float32),
        "ypT0": torch.tensor([item["ypT0"] for item in batch], dtype=torch.float32),
        "ypN0": torch.tensor([item["ypN0"] for item in batch], dtype=torch.float32),
        "pattern": torch.tensor([item["pattern"] for item in batch], dtype=torch.long),
    }
