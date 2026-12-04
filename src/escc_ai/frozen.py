from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from escc_ai.data import PatientCacheDataset, collate_patients


@torch.inference_mode()
def score_rows(model, rows, device, batch_size):
    loader = DataLoader(PatientCacheDataset(rows=rows), batch_size=batch_size, collate_fn=collate_patients)
    model.eval()
    logits = []
    for batch in loader:
        prediction = model(batch['x'].to(device), batch['valid'].to(device))
        logits.extend(prediction['ypT0N0_logit'].cpu().double().tolist())
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite model score')
    return np.asarray(logits)


def probabilities(logits, intercept):
    return np.exp(-np.logaddexp(0, -(np.asarray(logits) + intercept)))


def freeze_operating_point(logits, labels):
    labels = np.asarray(labels, dtype=int)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Development calibration requires both outcome classes')
    low, high = -float(np.max(logits)) - 50, -float(np.min(logits)) + 50
    for _ in range(100):
        middle = (low + high) / 2
        if probabilities(logits, middle).mean() < labels.mean():
            low = middle
        else:
            high = middle
    intercept = (low + high) / 2
    scores = probabilities(logits, intercept)
    negatives = np.sort(scores[labels == 0])[::-1]
    allowed_false_positives = len(negatives) // 10
    threshold = math.nextafter(float(negatives[allowed_false_positives]), math.inf)
    return {'calibration': 'intercept_only_logit', 'intercept': intercept, 'threshold': threshold,
            'positive_if': 'p >= threshold', 'n_calibration': len(labels),
            'n_calibration_events': int(labels.sum()),
            'development_specificity': float(np.mean(negatives < threshold))}
