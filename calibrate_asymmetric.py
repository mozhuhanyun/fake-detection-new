"""
Validation-set calibration for asymmetric debate results.

Recommended use:
  1. Run asymmetric_debate on validation data.
  2. Run asymmetric_debate on test data.
  3. Train calibration rules on validation results and apply them to test results.

Example:
  python calibrate_asymmetric.py --train results/val_asym.json --test results/test_asym.json

For quick diagnostics on one file only:
  python calibrate_asymmetric.py --diagnose results/experiment_with_metrics_xxx.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from copy import deepcopy

from utils.evaluation import classification_report, format_report, normalize_label, safe_confidence


LABELS = ["True", "False", "Uncertain"]
SIGNAL_NAMES = ["judge", "programmatic", "pro2", "con2"]


def load_result(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_items(path: str) -> list[dict]:
    data = load_result(path)
    try:
        return data["methods"]["asymmetric_debate"]
    except KeyError as exc:
        raise KeyError(f"{path} lacks methods.asymmetric_debate") from exc


def get_signals(item: dict) -> dict:
    final = item.get("final_verdict", {})
    pro2 = item.get("round2", {}).get("pro", {})
    con2 = item.get("round2", {}).get("con", {})
    return {
        "judge": normalize_label(final.get("final_verdict")),
        "programmatic": normalize_label(final.get("programmatic_verdict")),
        "pro2": normalize_label(pro2.get("revised_judgment")),
        "con2": normalize_label(con2.get("revised_judgment")),
        "pro_conf": safe_confidence(pro2.get("revised_confidence")),
        "con_conf": safe_confidence(con2.get("revised_confidence")),
    }


def signal_label(signal: str, item: dict) -> str:
    return get_signals(item)[signal]


def evaluate_signal(items: list[dict], signal: str) -> dict:
    pairs = [(item["ground_truth"], signal_label(signal, item)) for item in items]
    return classification_report(pairs)


def raw_prediction(item: dict) -> str:
    return normalize_label(item.get("final_verdict", {}).get("final_verdict"))


def evaluate_raw(items: list[dict]) -> dict:
    pairs = [(item["ground_truth"], raw_prediction(item)) for item in items]
    return classification_report(pairs)


def pattern_key(item: dict) -> tuple[str, str, str, str]:
    signals = get_signals(item)
    return tuple(signals[name] for name in SIGNAL_NAMES)


def learn_pattern_table(items: list[dict], min_count: int = 2) -> dict:
    """Learn exact signal-pattern -> label mapping from validation results."""
    table = {}
    buckets = defaultdict(Counter)
    for item in items:
        buckets[pattern_key(item)][normalize_label(item["ground_truth"])] += 1

    for key, counts in buckets.items():
        total = sum(counts.values())
        label, count = counts.most_common(1)[0]
        if total >= min_count:
            table["|".join(key)] = {
                "label": label,
                "count": total,
                "accuracy": count / total,
                "distribution": dict(counts),
            }
    return table


def best_signal_by_class(items: list[dict]) -> dict:
    """Pick which signal has the best per-class F1 on validation data."""
    best = {}
    for label in LABELS:
        candidates = []
        for signal in SIGNAL_NAMES:
            report = evaluate_signal(items, signal)
            candidates.append((report["per_class"][label]["f1"], signal))
        best[label] = max(candidates)[1]
    return best


def calibrated_prediction(item: dict, table: dict, class_signal: dict) -> str:
    key = "|".join(pattern_key(item))
    if key in table and table[key]["accuracy"] >= 0.6:
        return table[key]["label"]

    signals = get_signals(item)
    votes = Counter(signals[name] for name in SIGNAL_NAMES)
    if votes.most_common(1)[0][1] >= 3:
        return votes.most_common(1)[0][0]

    # Class-wise calibrated vote: each class trusts the signal that performed
    # best for that class on validation data.
    class_votes = Counter()
    for label, signal in class_signal.items():
        if signals[signal] == label:
            class_votes[label] += 1

    if class_votes:
        top_count = class_votes.most_common(1)[0][1]
        winners = [label for label, count in class_votes.items() if count == top_count]
        if len(winners) == 1:
            return winners[0]

    # Last fallback: use confidence-weighted pro/con when they agree or are close.
    pro = signals["pro2"]
    con = signals["con2"]
    if pro == con:
        return pro
    if abs(signals["pro_conf"] - signals["con_conf"]) < 0.12:
        return "Uncertain"
    return pro if signals["pro_conf"] > signals["con_conf"] else con


def evaluate_calibration(items: list[dict], table: dict, class_signal: dict) -> dict:
    pairs = [
        (item["ground_truth"], calibrated_prediction(item, table, class_signal))
        for item in items
    ]
    return classification_report(pairs)


def build_calibrated_items(items: list[dict], table: dict, class_signal: dict) -> list[dict]:
    calibrated_items = []
    for item in items:
        calibrated = deepcopy(item)
        prediction = calibrated_prediction(item, table, class_signal)
        calibrated["calibrated_final_verdict"] = prediction
        calibrated["calibration"] = {
            "method": "validation_set_signal_calibration",
            "signals": get_signals(item),
            "pattern_key": "|".join(pattern_key(item)),
            "pattern_rule": table.get("|".join(pattern_key(item))),
            "class_signal": class_signal,
        }
        calibrated_items.append(calibrated)
    return calibrated_items


def build_visual_summary(result: dict) -> str:
    """Build a console-style metric summary for saved result JSON."""
    parts = [
        "=" * 60,
        "Evaluation of the results of the experiment (Three categories: True/False/Uncertain) ",
        "=" * 60,
    ]
    for method_name, report in result.get("metrics", {}).items():
        parts.append("")
        parts.append(f"--- {method_name} ---")
        parts.append(format_report(report))
    return "\n".join(parts)


def put_visual_summary_first(result: dict) -> None:
    """Keep visual_summary as the first top-level key in JSON output."""
    visual_summary = build_visual_summary(result)
    reordered = {"visual_summary": visual_summary}
    reordered.update(result)
    result.clear()
    result.update(reordered)


def save_calibrated_result(
    train_path: str,
    test_path: str,
    output_path: str,
    table: dict,
    class_signal: dict,
    min_count: int,
) -> dict:
    result = load_result(test_path)
    test_items = result["methods"]["asymmetric_debate"]
    calibrated_items = build_calibrated_items(test_items, table, class_signal)
    calibrated_report = classification_report([
        (item["ground_truth"], item["calibrated_final_verdict"])
        for item in calibrated_items
    ])

    result.setdefault("methods", {})["asymmetric_debate_calibrated"] = calibrated_items
    result.setdefault("metrics", {})["asymmetric_debate_calibrated"] = calibrated_report
    result["calibration_metadata"] = {
        "method": "validation_set_signal_calibration",
        "train_file": train_path,
        "test_file": test_path,
        "pattern_min_count": min_count,
        "pattern_rule_count": len(table),
        "pattern_rules": table,
        "class_signal": class_signal,
        "note": "Fit on validation labels only. Reserve test labels for scoring.",
    }
    put_visual_summary_first(result)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def print_signal_diagnostics(items: list[dict]) -> None:
    print("\n Basic signal performance: ")
    for signal in SIGNAL_NAMES:
        report = evaluate_signal(items, signal)
        preds = Counter(signal_label(signal, item) for item in items)
        print(
            f"- {signal}: acc={report['accuracy']:.4f}, "
            f"macro_f1={report['macro']['f1']:.4f}, preds={dict(preds)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Asymmetric debate validation set calibration")
    parser.add_argument("--train", help="Validation or training results in JSON format")
    parser.add_argument("--test", help="Held-out test results in JSON format")
    parser.add_argument("--diagnose", help="Inspect one run without fitting a production rule")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum number of validation observations per pattern")
    parser.add_argument("--output", help="Output JSON path. The default adds _calibrated to the test filename.")
    args = parser.parse_args()

    if args.diagnose:
        items = load_items(args.diagnose)
        print(f"Diagnostic input: {args.diagnose}")
        print_signal_diagnostics(items)
        table = learn_pattern_table(items, min_count=args.min_count)
        class_signal = best_signal_by_class(items)
        print("\n In-sample diagnostics only. Exclude these scores from held-out results. ")
        print(f"Learned pattern count: {len(table)}")
        print(f"Best signal by class: {class_signal}")
        print("\n--- raw asymmetric_debate ---")
        print(format_report(evaluate_raw(items)))
        print("\n--- asymmetric_debate_calibrated ---")
        print(format_report(evaluate_calibration(items, table, class_signal)))
        return

    if not args.train or not args.test:
        parser.error("Please --train and --test, Or use it --diagnose Single document diagnosis")

    train_items = load_items(args.train)
    test_items = load_items(args.test)

    print(f"Training calibration: {args.train}")
    print_signal_diagnostics(train_items)
    table = learn_pattern_table(train_items, min_count=args.min_count)
    class_signal = best_signal_by_class(train_items)
    print(f"\n Learned pattern count: {len(table)}")
    print(f"Best signal by class: {class_signal}")

    print(f"\n Apply to test set: {args.test}")
    print("\n--- raw asymmetric_debate ---")
    print(format_report(evaluate_raw(test_items)))
    print("\n--- asymmetric_debate_calibrated ---")
    calibrated_report = evaluate_calibration(test_items, table, class_signal)
    print(format_report(calibrated_report))

    output_path = args.output
    if not output_path:
        root, ext = os.path.splitext(args.test)
        output_path = f"{root}_calibrated{ext or '.json'}"

    save_calibrated_result(
        args.train,
        args.test,
        output_path,
        table,
        class_signal,
        args.min_count,
    )
    print(f"\n The calibration results have been saved: {output_path}")


if __name__ == "__main__":
    main()
