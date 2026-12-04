from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_2p5d import PatientModel, _metrics, _sha256, load_manifest_rows
from escc_ai.data import cache_settings
from escc_ai.frozen import probabilities, score_rows
from escc_ai.preprocess import CACHE_PROTOCOL


def main():
    parser = argparse.ArgumentParser(description='One temporal evaluation for a selected frozen release')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    target = args.run_dir / 'final_time_validation.json'
    if target.exists():
        raise FileExistsError(target)
    release_path = args.run_dir / 'frozen.json'
    frozen = json.loads(release_path.read_text())
    checkpoint_path = args.run_dir / 'best.pt'
    if _sha256(checkpoint_path) != frozen['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint checksum mismatch')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('config', {}).get('input_protocol', {}).get('cache_protocol') != CACHE_PROTOCOL:
        raise ValueError('Frozen input protocol mismatch. Use the original preprocessing and evaluation version for historical checkpoints.')
    if checkpoint['args']['smoke']:
        raise ValueError('Smoke checkpoints cannot be released')
    rows = load_manifest_rows(args.manifest, 'time_validation')
    if cache_settings(rows) != checkpoint['config']['input_protocol']['settings']:
        raise ValueError('Temporal cache settings differ from the frozen development settings')
    if set(frozen['development_ids']).intersection(row['patient_id'] for row in rows):
        raise ValueError('Patient overlap between development and temporal evaluation')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PatientModel().to(device)
    model.load_state_dict(checkpoint['model'])
    logits = score_rows(model, rows, device, args.batch_size)
    scores = probabilities(logits, frozen['intercept'])
    labels = np.asarray([int(row['ypT0N0']) for row in rows])
    calls = scores >= frozen['threshold']
    positive = labels == 1
    nodal_residual = np.asarray([row['ypT0'] == '1' and row['ypN0'] == '0' for row in rows])

    def fraction(mask, denominator):
        count = int((mask & denominator).sum())
        total = int(denominator.sum())
        return {'count': count, 'denominator': total, 'rate': count / total if total else None}

    report = {'n': len(rows), 'events': int(labels.sum()), 'release_sha256': _sha256(release_path),
              'threshold': frozen['threshold'], 'brier': float(np.mean((scores-labels)**2)),
              **_metrics(labels.tolist(), scores.tolist()),
              'sensitivity': fraction(calls, positive), 'specificity': fraction(~calls, ~positive),
              'ppv': fraction(positive, calls), 'npv': fraction(~positive, ~calls),
              'ypT0Nplus_false_positive': fraction(calls, nodal_residual),
              'ypT0Nplus_false_positive_ids': [row['patient_id'] for row, flag in zip(rows, calls & nodal_residual) if flag],
              'tn': int(np.sum(~calls & (labels == 0))), 'fp': int(np.sum(calls & (labels == 0))),
              'fn': int(np.sum(~calls & (labels == 1))), 'tp': int(np.sum(calls & (labels == 1))),
              'predictions': [{'patient_id': row['patient_id'], 'ypT0N0': int(label), 'p': float(score)}
                              for row, label, score in zip(rows, labels, scores)]}
    with target.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
