"""Normalize labels, aggregate judgments and evaluate predictions."""
from collections import Counter, defaultdict

from config import LABELS, LABEL_ALIASES


def normalize_label(value: object, default: str = "Uncertain") -> str:
    """Map equivalent labels to True, False or Uncertain."""
    if value is None:
        return default

    text = str(value).strip()
    if text in LABELS:
        return text

    normalized = (
        text.lower()
        .replace("_", " ")
        .replace(" (", "(")
        .replace(") ", ")")
        .strip(" .. :: \"'`")
    )
    if normalized in LABEL_ALIASES:
        return LABEL_ALIASES[normalized]

    for key, label in LABEL_ALIASES.items():
        if key in normalized:
            return label

    return default


def safe_confidence(value: object, default: float = 0.5) -> float:
    """Clamp confidence to the unit interval."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, confidence))


def confidence_weighted_vote(judgments: list[dict], label_key: str, confidence_key: str) -> tuple[str, dict]:
    """Combine judgments with confidence weights."""
    scores = {label: 0.0 for label in LABELS}
    counts = Counter()

    for item in judgments:
        label = normalize_label(item.get(label_key))
        confidence = safe_confidence(item.get(confidence_key))
        scores[label] += confidence
        counts[label] += 1

    max_score = max(scores.values()) if scores else 0.0
    winners = [label for label, score in scores.items() if score == max_score]
    if len(winners) == 1:
        return winners[0], scores

    # In equal shares, preference is given to those with a larger number of votes. The ruling was not a fair vote, but it was a matter of opinion.
    max_count = max(counts[label] for label in winners)
    count_winners = [label for label in winners if counts[label] == max_count]
    if len(count_winners) == 1:
        return count_winners[0], scores
    return "Uncertain", scores


def classification_report(pairs: list[tuple[str, str]]) -> dict:
    """Compute accuracy, macro averages, class metrics and the confusion matrix."""
    confusion = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    normalized_pairs = []

    for actual, predicted in pairs:
        gt = normalize_label(actual)
        pred = normalize_label(predicted)
        normalized_pairs.append((gt, pred))
        confusion[gt][pred] += 1

    total = len(normalized_pairs)
    correct = sum(1 for gt, pred in normalized_pairs if gt == pred)
    accuracy = correct / total if total else 0.0

    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[label].values()),
        }

    macro = defaultdict(float)
    for metrics in per_class.values():
        macro["precision"] += metrics["precision"]
        macro["recall"] += metrics["recall"]
        macro["f1"] += metrics["f1"]

    for key in macro:
        macro[key] /= len(LABELS)

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "per_class": per_class,
        "macro": dict(macro),
        "confusion": confusion,
    }


def format_report(report: dict) -> str:
    """Format metrics for console output."""
    lines = [
        f"Accuracy: {report['accuracy']:.2%} ({report['correct']}/{report['total']})",
        f"{'Category':<11} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<11}",
        "-" * 54,
    ]
    for label in LABELS:
        metrics = report["per_class"][label]
        lines.append(
            f"{label:<11} {metrics['precision']:<12.2%} "
            f"{metrics['recall']:<12.2%} {metrics['f1']:<12.2%} {metrics['support']:<11}"
        )

    macro = report["macro"]
    lines.extend([
        "-" * 54,
        f"{'Macro':<11} {macro['precision']:<12.2%} {macro['recall']:<12.2%} {macro['f1']:<12.2%}",
        "",
        "Confusion matrix (rows = actual, columns = predicted)",
        f"{'':11} {'True':<11} {'False':<11} {'Uncertain':<11}",
    ])

    for actual in LABELS:
        row = f"{actual:<11}"
        for predicted in LABELS:
            row += f" {report['confusion'][actual][predicted]:<11}"
        lines.append(row)

    return "\n".join(lines)

