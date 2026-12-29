"""Classification evaluation harness: metrics + readable report.

Companion to `classify.py` / `dataset.py`. Given a fitted `Classifier`
(or raw predictions) and a held-out test set, computes:

* overall accuracy,
* per-class precision / recall / F1,
* **macro** precision / recall / F1 (unweighted mean across classes — the
  right summary for class-imbalanced corpora, where accuracy alone is
  misleading),
* a confusion matrix (rows = true label, columns = predicted label).

`format_eval(result)` renders a labeled confusion-matrix grid plus the
metrics as a readable, recordable text block — for a demo or a log, not a
`repr` dump.

This module is pure Python: NO numpy/sklearn/torch import. The metrics are
computed directly from the true/predicted label lists, so the harness is
importable and usable without the `ml` extra (you only need the extra to
*train* a classifier and produce predictions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.analyses.ml.classify import Classifier, ClassifierInput


@dataclass(frozen=True)
class EvalResult:
    """Computed classification metrics over a held-out test set.

    `labels` is the sorted union of true + predicted labels (so the
    confusion matrix and per-class metrics share one consistent axis order).
    `confusion[i][j]` is the count of samples whose TRUE label is
    ``labels[i]`` and PREDICTED label is ``labels[j]``.
    """

    labels: list[str]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]  # label -> {precision, recall, f1, support}
    confusion: list[list[int]]
    n_samples: int


def _safe_div(num: float, den: float) -> float:
    """Return num/den, or 0.0 when den == 0 (the convention for empty classes)."""
    return num / den if den else 0.0


def compute_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> EvalResult:
    """Compute accuracy, per-class + macro P/R/F1, and a confusion matrix.

    Both inputs are parallel label sequences. The label axis is the sorted
    union of all labels appearing in either sequence — so a class the model
    never predicts (or one absent from the test set) still gets a row/column
    and a 0 in the relevant metric, rather than silently vanishing.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"compute_metrics: length mismatch ({len(y_true)} vs {len(y_pred)})"
        )

    labels = sorted(set(y_true) | set(y_pred))
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)

    confusion = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        confusion[index[t]][index[p]] += 1

    total = len(y_true)
    correct = sum(confusion[i][i] for i in range(n))
    accuracy = _safe_div(correct, total)

    per_class: dict[str, dict[str, float]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for i, label in enumerate(labels):
        tp = confusion[i][i]
        # Column sum minus the diagonal = false positives for this class.
        fp = sum(confusion[r][i] for r in range(n)) - tp
        # Row sum minus the diagonal = false negatives for this class.
        fn = sum(confusion[i][c] for c in range(n)) - tp
        support = sum(confusion[i][c] for c in range(n))

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(support),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro_precision = _safe_div(sum(precisions), n)
    macro_recall = _safe_div(sum(recalls), n)
    macro_f1 = _safe_div(sum(f1s), n)

    return EvalResult(
        labels=labels,
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion=confusion,
        n_samples=total,
    )


def evaluate(
    clf: Classifier,
    X_test: Any,
    y_test: Sequence[str],
    *,
    input_spec: ClassifierInput | None = None,
) -> EvalResult:
    """Predict and score; provide the live input spec for manifest-backed vectors.

    Without an input spec, raw-matrix predictors need only implement
    ``predict(X_test)``.
    """
    if input_spec is None:
        y_pred = clf.predict(X_test)
    else:
        y_pred = clf.predict(X_test, input_spec=input_spec)
    return compute_metrics(list(y_test), list(y_pred))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _truncate(label: str, width: int) -> str:
    """Truncate `label` to `width` chars with an ellipsis when over-long."""
    if len(label) <= width:
        return label
    if width <= 1:
        return label[:width]
    return label[: width - 1] + "…"  # … ellipsis


def format_eval(result: EvalResult, *, title: str = "Classification report") -> str:
    """Render an `EvalResult` as a readable, recordable text report.

    Produces a labeled confusion-matrix grid (rows = true, cols =
    predicted) followed by per-class and macro metrics. Designed to be
    pasted into a demo transcript or a log — not a `repr` dump.
    """
    lines: list[str] = []
    sep = "=" * 60
    lines.append(sep)
    lines.append(title)
    lines.append(sep)
    lines.append(f"samples : {result.n_samples}")
    lines.append(f"accuracy: {result.accuracy:.3f}")
    lines.append(
        f"macro   : precision={result.macro_precision:.3f} "
        f"recall={result.macro_recall:.3f} f1={result.macro_f1:.3f}"
    )
    lines.append("")

    labels = result.labels
    # Column width: wide enough for the widest (truncated) label or count.
    head_w = 8
    label_w = min(max((len(label) for label in labels), default=4), head_w)
    cell_w = max(head_w, label_w + 1)

    # Confusion matrix header: predicted labels across the top.
    lines.append("confusion matrix (rows=true, cols=predicted):")
    header = " " * (label_w + 2) + "".join(
        f"{_truncate(label, cell_w - 1):>{cell_w}}" for label in labels
    )
    lines.append(header)
    for i, label in enumerate(labels):
        row_cells = "".join(
            f"{result.confusion[i][j]:>{cell_w}}" for j in range(len(labels))
        )
        lines.append(f"{_truncate(label, label_w):<{label_w}}  {row_cells}")
    lines.append("")

    # Per-class metrics table.
    lines.append("per-class metrics:")
    name_w = max((len(label) for label in labels), default=5)
    name_w = max(name_w, len("class"))
    lines.append(
        f"  {'class':<{name_w}}  {'precision':>9}  {'recall':>7}  "
        f"{'f1':>6}  {'support':>7}"
    )
    for label in labels:
        m = result.per_class[label]
        lines.append(
            f"  {label:<{name_w}}  {m['precision']:>9.3f}  {m['recall']:>7.3f}  "
            f"{m['f1']:>6.3f}  {int(m['support']):>7}"
        )
    lines.append(sep)
    return "\n".join(lines)


__all__ = [
    "EvalResult",
    "compute_metrics",
    "evaluate",
    "format_eval",
]
