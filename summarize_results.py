"""Summarize metrics from stored experiments."""
import argparse
import json


METHOD_NAMES = {
    "single": "Direct classification",
    "majority_vote": "Majority vote",
    "debate": "Symmetric debate",
    "asymmetric_debate": "Asymmetric debate",
}


def main():
    parser = argparse.ArgumentParser(description="Summary of experimental outcome indicators")
    parser.add_argument("result_file", help="results/experiment_with_metrics_*.json")
    args = parser.parse_args()

    with open(args.result_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for method in ["single", "majority_vote", "debate", "asymmetric_debate"]:
        if method not in data.get("metrics", {}):
            continue
        report = data["metrics"][method]
        macro = report["macro"]
        rows.append({
            "method": METHOD_NAMES.get(method, method),
            "accuracy": report["accuracy"],
            "precision_macro": macro["precision"],
            "recall_macro": macro["recall"],
            "f1_macro": macro["f1"],
            "n_samples": report["total"],
        })

    headers = ["method", "accuracy", "precision_macro", "recall_macro", "f1_macro", "n_samples"]
    widths = {
        "method": max([len("method")] + [len(row["method"]) for row in rows]),
        "accuracy": 10,
        "precision_macro": 16,
        "recall_macro": 12,
        "f1_macro": 10,
        "n_samples": 10,
    }

    header = (
        f"{'method':<{widths['method']}} "
        f"{'accuracy':>{widths['accuracy']}} "
        f"{'precision_macro':>{widths['precision_macro']}} "
        f"{'recall_macro':>{widths['recall_macro']}} "
        f"{'f1_macro':>{widths['f1_macro']}} "
        f"{'n_samples':>{widths['n_samples']}}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['method']:<{widths['method']}} "
            f"{row['accuracy']:>{widths['accuracy']}.4f} "
            f"{row['precision_macro']:>{widths['precision_macro']}.4f} "
            f"{row['recall_macro']:>{widths['recall_macro']}.4f} "
            f"{row['f1_macro']:>{widths['f1_macro']}.4f} "
            f"{row['n_samples']:>{widths['n_samples']}}"
        )


if __name__ == "__main__":
    main()
