from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.training.metrics import (  # noqa: E402
    accuracy_from_confusion,
    balanced_accuracy_from_confusion,
    confusion_matrix,
    confusion_to_csv_rows,
    macro_f1_from_confusion,
    mean_absolute_error,
    quadratic_weighted_kappa_from_confusion,
    within_one_accuracy,
)


def test_confusion_matrix_basic() -> None:
    cm = confusion_matrix([0, 0, 1], [0, 1, 1], num_classes=2)
    assert cm == [[1, 1], [0, 1]]


def test_macro_f1_and_balanced_accuracy() -> None:
    cm = [[1, 1], [0, 1]]
    macro_f1 = macro_f1_from_confusion(cm)
    bal_acc = balanced_accuracy_from_confusion(cm)
    acc = accuracy_from_confusion(cm)
    assert abs(macro_f1 - (2 / 3)) < 1e-6
    assert abs(bal_acc - 0.75) < 1e-6
    assert abs(acc - (2 / 3)) < 1e-6


def test_within_one_and_mae() -> None:
    y_true = [0, 2, 3]
    y_pred = [1, 2, 1]
    assert abs(within_one_accuracy(y_true, y_pred) - (2 / 3)) < 1e-6
    assert abs(mean_absolute_error(y_true, y_pred) - (1 + 0 + 2) / 3) < 1e-6


def test_qwk_perfect_is_one() -> None:
    cm = [
        [5, 0, 0],
        [0, 7, 0],
        [0, 0, 9],
    ]
    assert abs(quadratic_weighted_kappa_from_confusion(cm) - 1.0) < 1e-9


def test_confusion_to_csv_rows_shape() -> None:
    cm = [[1, 2], [3, 4]]
    rows = confusion_to_csv_rows(cm, labels=["A", "B"])
    assert rows[0] == ["true\\pred", "A", "B"]
    assert rows[1] == ["A", "1", "2"]
    assert rows[2] == ["B", "3", "4"]
