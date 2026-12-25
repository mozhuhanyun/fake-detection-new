"""Run selected inference methods on a fixed LIAR sample and save the results."""
import argparse
import csv
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import LABELS
from data.sample_data import SAMPLE_DATA
from debate_engine import AsymmetricDebateEngine, AsymmetricRubricDebateEngine, BaselineEngine, DebateEngine, save_results
from utils.evaluation import classification_report, format_report, normalize_label


def load_liar_data(
    split: str = "test",
    limit: int | None = 10,
    sample_random: bool = False,
    seed: int = 42,
) -> list[dict]:
    """Load the prepared three-class LIAR data."""
    csv_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        f"liar_3class_{split}.csv",
    )

    data = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                "id": row["id"],
                "content": row["statement"],
                "label": normalize_label(row["label"]),
                "speaker": row.get("speaker", ""),
                "context": row.get("context", ""),
                "justification": row.get("justification", ""),
            })
            if limit and not sample_random and len(data) >= limit:
                break
    if sample_random and limit:
        rng = random.Random(seed)
        sample_size = min(limit, len(data))
        selected_indices = sorted(rng.sample(range(len(data)), sample_size))
        data = [data[index] for index in selected_indices]
    return data


def make_blind_item(item: dict) -> dict:
    """Construct the visible input without the reference label or justification."""
    return {
        "id": item["id"],
        "content": item["content"],
        "speaker": item.get("speaker", ""),
        "context": item.get("context", ""),
    }


def run_items_with_order(
    data: list[dict],
    sample_workers: int,
    process_item,
) -> list[dict]:
    """Run claims concurrently and restore sample order."""
    sample_workers = max(1, min(sample_workers, len(data)))

    if sample_workers == 1:
        return [
            process_item(index, item)
            for index, item in enumerate(data, start=1)
        ]

    ordered_results = [None] * len(data)
    print(f"Concurrent claims: {sample_workers} claims. Results retain input order.")

    with ThreadPoolExecutor(max_workers=sample_workers) as executor:
        future_to_index = {
            executor.submit(process_item, index, item): index
            for index, item in enumerate(data, start=1)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            ordered_results[index - 1] = future.result()
            print(f"[Done {index}/{len(data)}] {data[index - 1]['id']}")

    return ordered_results


def run_experiment(
    data: list[dict] | None = None,
    methods: list[str] | None = None,
    sample_workers: int = 1,
    sampling: dict | None = None,
) -> dict:
    """Evaluate the selected methods on a common sample."""
    if data is None:
        data = SAMPLE_DATA
    if methods is None:
        methods = ["debate", "asymmetric_debate", "single", "majority_vote"]

    debate_engine = DebateEngine()
    asymmetric_engine = AsymmetricDebateEngine()
    asymmetric_rubric_engine = AsymmetricRubricDebateEngine()
    baseline_engine = BaselineEngine()

    all_results = {
        "experiment_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(data),
        "label_space": LABELS,
        "runtime": {
            "sample_workers": max(1, sample_workers),
            "order_preserved": True,
        },
        "sampling": sampling or {},
        "evaluation_protocol": {
            "blind_evaluation": True,
            "model_visible_fields": ["statement/content", "speaker", "context"],
            "held_out_fields": ["label/ground_truth", "justification"],
            "note": "Reference labels and justifications are used only for scoring after prediction, and are excluded from every Agent prompt. ",
        },
        "methods": {},
    }

    if "debate" in methods:
        print("\n" + "=" * 60)
        print("Experimental methods: Symmetric debate")
        print("=" * 60)

        def process_debate_item(index: int, item: dict) -> dict:
            print(f"\n[{index}/{len(data)}] Processing: {item['id']}")
            blind_item = make_blind_item(item)
            result = debate_engine.run_debate(
                news_content=blind_item["content"],
                news_id=blind_item["id"],
                speaker=blind_item.get("speaker", ""),
                context=blind_item.get("context", ""),
            )
            result["ground_truth"] = item["label"]
            result["justification"] = item.get("justification", "")
            return result

        debate_results = run_items_with_order(data, sample_workers, process_debate_item)
        all_results["methods"]["debate"] = debate_results

    if "asymmetric_debate" in methods:
        print("\n" + "=" * 60)
        print("Experimental methods: Asymmetric debate")
        print("=" * 60)

        def process_asymmetric_item(index: int, item: dict) -> dict:
            print(f"\n[{index}/{len(data)}] Processing: {item['id']}")
            blind_item = make_blind_item(item)
            result = asymmetric_engine.run_debate(
                news_content=blind_item["content"],
                news_id=blind_item["id"],
                speaker=blind_item.get("speaker", ""),
                context=blind_item.get("context", ""),
            )
            result["ground_truth"] = item["label"]
            result["justification"] = item.get("justification", "")
            return result

        asymmetric_results = run_items_with_order(data, sample_workers, process_asymmetric_item)
        all_results["methods"]["asymmetric_debate"] = asymmetric_results

    if "asymmetric_debate_rubric" in methods:
        print("\n" + "=" * 60)
        print("Experimental methods: Asymmetric debate with a fixed rubric")
        print("=" * 60)

        def process_asymmetric_rubric_item(index: int, item: dict) -> dict:
            print(f"\n[{index}/{len(data)}] Processing: {item['id']}")
            blind_item = make_blind_item(item)
            result = asymmetric_rubric_engine.run_debate(
                news_content=blind_item["content"],
                news_id=blind_item["id"],
                speaker=blind_item.get("speaker", ""),
                context=blind_item.get("context", ""),
            )
            result["ground_truth"] = item["label"]
            result["justification"] = item.get("justification", "")
            return result

        asymmetric_rubric_results = run_items_with_order(data, sample_workers, process_asymmetric_rubric_item)
        all_results["methods"]["asymmetric_debate_rubric"] = asymmetric_rubric_results

    if "single" in methods:
        print("\n" + "=" * 60)
        print("Experimental methods: Direct classification")
        print("=" * 60)

        def process_single_item(index: int, item: dict) -> dict:
            print(f"[{index}/{len(data)}] Processing: {item['id']}")
            blind_item = make_blind_item(item)
            result = baseline_engine.run_single(
                news_content=blind_item["content"],
                news_id=blind_item["id"],
                speaker=blind_item.get("speaker", ""),
                context=blind_item.get("context", ""),
            )
            result["ground_truth"] = item["label"]
            result["justification"] = item.get("justification", "")
            return result

        single_results = run_items_with_order(data, sample_workers, process_single_item)
        all_results["methods"]["single"] = single_results

    if "majority_vote" in methods:
        print("\n" + "=" * 60)
        print("Experimental methods: Independent majority vote")
        print("=" * 60)

        def process_vote_item(index: int, item: dict) -> dict:
            print(f"[{index}/{len(data)}] Processing: {item['id']}")
            blind_item = make_blind_item(item)
            result = baseline_engine.run_majority_vote(
                news_content=blind_item["content"],
                news_id=blind_item["id"],
                speaker=blind_item.get("speaker", ""),
                context=blind_item.get("context", ""),
            )
            result["ground_truth"] = item["label"]
            result["justification"] = item.get("justification", "")
            return result

        vote_results = run_items_with_order(data, sample_workers, process_vote_item)
        all_results["methods"]["majority_vote"] = vote_results

    return all_results


def get_prediction(method_name: str, item: dict) -> str:
    """Read the predicted label from a method-specific record."""
    if method_name in ("debate", "asymmetric_debate", "asymmetric_debate_rubric"):
        return item.get("final_verdict", {}).get("final_verdict", "Uncertain")
    if method_name == "single":
        return item.get("result", {}).get("judgment", "Uncertain")
    if method_name == "majority_vote":
        return item.get("final_judgment", "Uncertain")
    return "Uncertain"


def evaluate_results(results: dict) -> dict:
    """Calculate three-class metrics and append them to the results."""
    header = "\n" + "=" * 60 + "\n Evaluation of the results of the experiment (Three categories: True/False/Uncertain) \n" + "=" * 60
    print(header)

    reports = {}
    visual_parts = [header.strip()]
    for method_name, method_results in results["methods"].items():
        print(f"\n--- {method_name} ---")
        pairs = [
            (item.get("ground_truth", ""), get_prediction(method_name, item))
            for item in method_results
        ]
        report = classification_report(pairs)
        reports[method_name] = report
        formatted_report = format_report(report)
        print(formatted_report)
        visual_parts.append(f"--- {method_name} ---\n{formatted_report}")

    visual_summary = "\n\n".join(visual_parts)
    results["metrics"] = reports
    reordered = {"visual_summary": visual_summary}
    reordered.update(results)
    results.clear()
    results.update(reordered)
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare classification methods on LIAR.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test", help="LIAR split")
    parser.add_argument("--limit", type=int, default=10, help="Number of records. Use 0 for the entire split.")
    parser.add_argument("--sample-workers", type=int, default=1, help="Concurrent claims. Start with two to check service stability.")
    parser.add_argument("--sample-random", action="store_true", help="Sample randomly instead of taking the first N records.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible sampling")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["debate", "asymmetric_debate", "asymmetric_debate_rubric", "single", "majority_vote"],
        default=["debate", "asymmetric_debate", "single", "majority_vote"],
        help="Methods to evaluate",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sample_limit = None if args.limit == 0 else args.limit

    liar_data = load_liar_data(
        split=args.split,
        limit=sample_limit,
        sample_random=args.sample_random,
        seed=args.seed,
    )

    print("=" * 60)
    print("Multi-agent misinformation detection - Compare experiments")
    print("=" * 60)
    print(f"Dataset: liar_3class_{args.split}")
    print(f"Sample size: {len(liar_data)}")
    print(f"True: {sum(1 for d in liar_data if d['label'] == 'True')}")
    print(f"False: {sum(1 for d in liar_data if d['label'] == 'False')}")
    print(f"Uncertain: {sum(1 for d in liar_data if d['label'] == 'Uncertain')}")
    print(f"Methods: {', '.join(args.methods)}")
    print(f"Concurrent claims: {max(1, args.sample_workers)}")
    print(f"Sample mode: {'random sample' if args.sample_random else 'first N records'}")
    if args.sample_random:
        print(f"Random seed: {args.seed}")

    experiment_results = run_experiment(
        data=liar_data,
        methods=args.methods,
        sample_workers=max(1, args.sample_workers),
        sampling={
            "split": args.split,
            "limit": sample_limit,
            "sample_random": args.sample_random,
            "seed": args.seed if args.sample_random else None,
        },
    )
    evaluate_results(experiment_results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(experiment_results, f"experiment_with_metrics_{timestamp}.json")
