from __future__ import annotations

from typing import Iterable


def confusion_matrix(y_true: Iterable[int], y_pred: Iterable[int], *, num_classes: int) -> list[list[int]]:
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred, strict=False):
        if t < 0 or t >= num_classes or p < 0 or p >= num_classes:
            raise ValueError(f"Label out of range: y_true={t}, y_pred={p}, num_classes={num_classes}")
        cm[t][p] += 1
    return cm


def per_class_recall_from_confusion(cm: list[list[int]]) -> list[float]:
    recalls: list[float] = []
    for i, row in enumerate(cm):
        denom = sum(row)
        recalls.append((cm[i][i] / denom) if denom else 0.0)
    return recalls


def per_class_precision_from_confusion(cm: list[list[int]]) -> list[float]:
    k = len(cm)
    precisions: list[float] = []
    for j in range(k):
        denom = sum(cm[i][j] for i in range(k))
        precisions.append((cm[j][j] / denom) if denom else 0.0)
    return precisions


def macro_f1_from_confusion(cm: list[list[int]]) -> float:
    recalls = per_class_recall_from_confusion(cm)
    precisions = per_class_precision_from_confusion(cm)
    f1s: list[float] = []
    for p, r in zip(precisions, recalls, strict=False):
        denom = p + r
        f1s.append((2 * p * r / denom) if denom else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def balanced_accuracy_from_confusion(cm: list[list[int]]) -> float:
    recalls = per_class_recall_from_confusion(cm)
    return sum(recalls) / len(recalls) if recalls else 0.0


def accuracy_from_confusion(cm: list[list[int]]) -> float:
    total = sum(sum(row) for row in cm)
    if total == 0:
        return 0.0
    correct = sum(cm[i][i] for i in range(min(len(cm), len(cm[0]) if cm else 0)))
    return correct / total


def within_one_accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    total = 0
    ok = 0
    for t, p in zip(y_true, y_pred, strict=False):
        total += 1
        if abs(p - t) <= 1:
            ok += 1
    return (ok / total) if total else 0.0


def mean_absolute_error(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    total = 0
    s = 0
    for t, p in zip(y_true, y_pred, strict=False):
        total += 1
        s += abs(p - t)
    return (s / total) if total else 0.0


def quadratic_weighted_kappa_from_confusion(cm: list[list[int]]) -> float:
    k = len(cm)
    if k == 0:
        return 0.0

    n = sum(sum(row) for row in cm)
    if n == 0:
        return 0.0

    # Histograms
    hist_true = [sum(cm[i]) for i in range(k)]
    hist_pred = [sum(cm[i][j] for i in range(k)) for j in range(k)]

    denom_scale = (k - 1) ** 2 if k > 1 else 1

    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_scale
            o = cm[i][j] / n
            e = (hist_true[i] / n) * (hist_pred[j] / n)
            num += w * o
            den += w * e

    if den == 0.0:
        return 0.0
    return 1.0 - (num / den)


def confusion_to_csv_rows(cm: list[list[int]], *, labels: list[str]) -> list[list[str]]:
    if len(cm) != len(labels):
        raise ValueError("labels length must match confusion matrix size")

    header = ["true\\pred", *labels]
    rows: list[list[str]] = [header]
    for i, row in enumerate(cm):
        rows.append([labels[i], *[str(v) for v in row]])
    return rows
