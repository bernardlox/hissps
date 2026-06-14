from __future__ import annotations

import numpy as np
import torch

from hissps.assay.assemble import HiSSPS
from hissps.cores.splitting import CoreLoader
from hissps.datum.notation import MetricReport
from hissps.interpretation import metrics


def evaluate_cohort(
    model: HiSSPS, loader: CoreLoader, device: torch.device, num_classes: int
) -> MetricReport:
    model.to(device)
    model.eval()
    probability_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            image = batch.image.to(device)
            output = model(image, batch.modality)
            probs = torch.softmax(output.logits, dim=-1)
            probability_batches.append(probs.cpu().numpy())
            label_batches.append(batch.label.cpu().numpy())
    probabilities = np.concatenate(probability_batches).astype(np.float64)
    labels = np.concatenate(label_batches).astype(np.int64)
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    return MetricReport(
        accuracy=metrics.accuracy(predictions, labels),
        macro_auc=metrics.macro_auc(probabilities, labels, num_classes),
        macro_f1=metrics.macro_f1(predictions, labels, num_classes),
        sensitivity=metrics.sensitivity(predictions, labels, num_classes),
        specificity=metrics.specificity(predictions, labels, num_classes),
        support=int(labels.size),
    )
