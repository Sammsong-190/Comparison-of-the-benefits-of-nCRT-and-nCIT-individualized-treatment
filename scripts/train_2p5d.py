from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from escc_ai.data import PatientCacheDataset, cache_settings, collate_patients, load_manifest_rows, stratified_development_split
from escc_ai.model import PatientModel
from escc_ai.preprocess import CACHE_PROTOCOL
from escc_ai.frozen import freeze_operating_point, score_rows


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_auc(y_true: list[float], y_score: list[float]) -> float | None:
    return float(roc_auc_score(y_true, y_score)) if len(set(y_true)) > 1 else None


def safe_ap(y_true: list[float], y_score: list[float]) -> float | None:
    return float(average_precision_score(y_true, y_score)) if any(y_true) else None


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, int]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    normalized = nn.functional.normalize(embeddings, dim=1)
    logits = normalized @ normalized.T / temperature
    diagonal = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
    logits = logits.masked_fill(diagonal, torch.finfo(logits.dtype).min)
    positive_mask = labels[:, None].eq(labels[None, :]) & ~diagonal
    positive_count = int(positive_mask.sum().detach().cpu())
    if positive_count == 0:
        return embeddings.sum() * 0.0, 0
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_anchor = -(log_prob * positive_mask).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
    valid_anchors = positive_mask.any(dim=1)
    return per_anchor[valid_anchors].mean(), positive_count


def _pos_weight(rows: list[dict[str, str]], key: str, device: torch.device) -> torch.Tensor:
    labels = np.asarray([float(row[key]) for row in rows], dtype=np.float32)
    positive = float(labels.sum())
    negative = float(len(labels) - positive)
    return torch.tensor([negative / max(positive, 1.0)], device=device)


def _metrics(labels: list[float], scores: list[float]) -> dict[str, float | None]:
    return {"auc": safe_auc(labels, scores), "ap": safe_ap(labels, scores)}


def run_epoch(
    model: PatientModel,
    loader: DataLoader,
    device: torch.device,
    pos_weights: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer | None = None,
    supcon_lambda: float = 0.0,
    supcon_temperature: float = 0.1,
) -> dict[str, object]:
    training = optimizer is not None
    model.train(training)
    criteria = {
        key: nn.BCEWithLogitsLoss(pos_weight=weight)
        for key, weight in pos_weights.items()
    }
    losses: list[float] = []
    task_losses = {"ypT0N0": [], "ypT0": [], "ypN0": [], "supcon": []}
    all_labels = {"ypT0N0": [], "ypT0": [], "ypN0": []}
    all_scores = {"ypT0N0": [], "ypT0": [], "ypN0": []}
    supcon_pairs = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        targets = {
            key: batch[key].to(device, non_blocking=True)
            for key in ("ypT0N0", "ypT0", "ypN0")
        }
        patterns = batch["pattern"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            output = model(x, valid)
            main_loss = criteria["ypT0N0"](output["ypT0N0_logit"], targets["ypT0N0"])
            ypt0_loss = criteria["ypT0"](output["ypT0_logit"], targets["ypT0"])
            ypn0_loss = criteria["ypN0"](output["ypN0_logit"], targets["ypN0"])
            contrastive_loss, batch_pairs = main_loss.new_zeros(()), 0
            if supcon_lambda > 0:
                contrastive_loss, batch_pairs = supervised_contrastive_loss(
                    output["supcon_projection"], patterns, temperature=supcon_temperature
                )
            loss = main_loss + 0.25 * ypt0_loss + 0.25 * ypn0_loss + supcon_lambda * contrastive_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

        losses.append(float(loss.detach().cpu()))
        task_losses["ypT0N0"].append(float(main_loss.detach().cpu()))
        task_losses["ypT0"].append(float(ypt0_loss.detach().cpu()))
        task_losses["ypN0"].append(float(ypn0_loss.detach().cpu()))
        task_losses["supcon"].append(float(contrastive_loss.detach().cpu()))
        supcon_pairs += batch_pairs
        for key in all_labels:
            all_labels[key].extend(targets[key].detach().cpu().tolist())
            all_scores[key].extend(torch.sigmoid(output[f"{key}_logit"]).detach().cpu().tolist())

    result: dict[str, object] = {
        "loss": float(np.mean(losses)),
        "main_loss": float(np.mean(task_losses["ypT0N0"])),
        "ypT0_loss": float(np.mean(task_losses["ypT0"])),
        "ypN0_loss": float(np.mean(task_losses["ypN0"])),
        "supcon_loss": float(np.mean(task_losses["supcon"])),
        "supcon_positive_pairs": supcon_pairs,
    }
    for key in all_labels:
        result[key] = _metrics(all_labels[key], all_scores[key])
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, help="Defaults to one quarter of --lr for pretrained weights, or --lr for a random baseline")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--internal-valid-fraction", type=float, default=0.2)
    parser.add_argument("--calibration-fraction", type=float, help="Optional prespecified development holdout for calibration")
    parser.add_argument("--internal-split-seed", type=int, default=20261202)
    weight_source = parser.add_mutually_exclusive_group()
    weight_source.add_argument("--pretrained-backbone", action="store_true")
    weight_source.add_argument("--backbone-weights", help="Local torchvision ResNet-18 state dict")
    parser.add_argument("--no-freeze-early-stages", action="store_true")
    parser.add_argument("--supcon", action="store_true")
    parser.add_argument("--supcon-lambda", type=float, default=0.05)
    parser.add_argument("--supcon-temperature", type=float, default=0.1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not (args.pretrained_backbone or args.backbone_weights or args.no_freeze_early_stages):
        parser.error('Provide --backbone-weights or --pretrained-backbone, or explicitly select --no-freeze-early-stages for a random baseline')
    if not 0.0 <= args.supcon_lambda <= 0.10:
        raise ValueError("supcon-lambda must be between 0 and 0.10")

    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError('Use a new empty run directory to avoid mixing frozen artifacts')
    manifest_path = Path(args.manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    development_rows = load_manifest_rows(manifest_path, "development", primary_only=True)
    settings = cache_settings(development_rows)
    if args.smoke or args.calibration_fraction is None:
        fitting_rows, calibration_rows = development_rows, []
    else:
        fitting_rows, calibration_rows = stratified_development_split(
            development_rows, args.calibration_fraction, args.internal_split_seed + 1)
    train_rows, internal_rows = stratified_development_split(
        fitting_rows,
        valid_fraction=args.internal_valid_fraction,
        seed=args.internal_split_seed,
    )
    train_set = PatientCacheDataset(rows=train_rows)
    internal_set = PatientCacheDataset(rows=internal_rows)
    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_patients,
    }
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    internal_loader = DataLoader(internal_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = PatientModel(pretrained_backbone=args.pretrained_backbone, backbone_weights=args.backbone_weights).to(device)
    if not args.no_freeze_early_stages:
        model.freeze_early_stages()
    backbone_lr = args.backbone_lr
    if backbone_lr is None:
        backbone_lr = args.lr / 4 if model.backbone.has_initial_weights else args.lr
    if min(backbone_lr, args.lr) <= 0:
        raise ValueError('Learning rates must be positive')
    optimizer = torch.optim.AdamW(
        [{'name': 'heads', 'params': [parameter for name, parameter in model.named_parameters()
                                     if parameter.requires_grad and not name.startswith('backbone.')]},
         {'name': 'backbone', 'params': [parameter for parameter in model.backbone.parameters()
                                         if parameter.requires_grad], 'lr': backbone_lr}],
        lr=args.lr,
        weight_decay=1e-4,
    )
    pos_weights = {
        key: _pos_weight(train_rows, key, device)
        for key in ("ypT0N0", "ypT0", "ypN0")
    }
    config = {
        "args": vars(args),
        "device": str(device),
        "development_rows_sha256": hashlib.sha256(json.dumps(development_rows, sort_keys=True).encode()).hexdigest(),
        "n_development": len(development_rows),
        "n_train": len(train_rows),
        "n_internal_validation": len(internal_rows),
        "n_calibration": len(calibration_rows),
        "learning_rates": {group['name']: group['lr'] for group in optimizer.param_groups},
        "primary_only": True,
        "time_validation_policy": "separate_frozen_evaluation_only",
        "backbone_weights_sha256": _sha256(Path(args.backbone_weights)) if args.backbone_weights else None,
        "loss_weights": {"ypT0N0": 1.0, "ypT0": 0.25, "ypN0": 0.25, "supcon": args.supcon_lambda if args.supcon else 0.0},
        "input_protocol": {
            "cache_protocol": CACHE_PROTOCOL,
            "settings": settings,
            "xy_spacing_mm": settings['xy_spacing_mm'],
            "z_spacing_policy": "native_approximately_5mm",
            "channels": "previous_central_next_axial_slice",
            "in_plane_peritumoral_expansion_mm": settings['radius_mm'],
            "z_axis_sensitivity": "plus_minus_one_native_slice",
        },
    }
    _save_json(output_dir / "config.json", config)

    history = []
    best_score = -float("inf")
    epochs = 1 if args.smoke else args.epochs
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            pos_weights,
            optimizer=optimizer,
            supcon_lambda=args.supcon_lambda if args.supcon else 0.0,
            supcon_temperature=args.supcon_temperature,
        )
        internal_metrics = run_epoch(
            model,
            internal_loader,
            device,
            pos_weights,
            optimizer=None,
            supcon_lambda=args.supcon_lambda if args.supcon else 0.0,
            supcon_temperature=args.supcon_temperature,
        )
        internal_main = internal_metrics["ypT0N0"]
        score = internal_main["auc"] if internal_main["auc"] is not None else (internal_main["ap"] or -float("inf"))
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "internal_validation": internal_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - started,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "args": vars(args),
                    "config": config,
                    "internal_validation": internal_metrics,
                },
                output_dir / "best.pt",
            )

    _save_json(output_dir / "history.json", history)
    if not calibration_rows:
        return
    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    logits = score_rows(model, calibration_rows, device, args.batch_size)
    release = freeze_operating_point(logits, [row['ypT0N0'] for row in calibration_rows])
    release.update({'checkpoint_sha256': _sha256(output_dir / 'best.pt'),
                    'development_ids': [row['patient_id'] for row in development_rows],
                    'calibration_ids': [row['patient_id'] for row in calibration_rows],
                    'internal_validation_ids': [row['patient_id'] for row in internal_rows]})
    _save_json(output_dir / 'frozen.json', release)


if __name__ == "__main__":
    main()
