"""Compare role removal and independent voting with full debate."""
import os
import sys
import json
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.llm_client import call_llm
from prompts.agent_prompts import AGENT_A_SYSTEM, AGENT_B_SYSTEM, AGENT_C_SYSTEM
from data.sample_data import SAMPLE_DATA
from debate_engine import DebateEngine, save_results
from config import RESULTS_DIR, LABELS


def ablation_remove_agent(data, removed_agent: str):
    """Remove one specialist and combine the two remaining assessments."""
    print(f"\n{'='*60}")
    print(f"Ablation without Agent {removed_agent}")
    print(f"{'='*60}")

    all_agents = {
        "A": {"name": "Fact checker", "system_prompt": AGENT_A_SYSTEM},
        "B": {"name": "Logic analyst", "system_prompt": AGENT_B_SYSTEM},
        "C": {"name": "Communication analyst", "system_prompt": AGENT_C_SYSTEM},
    }

    active_agents = {k: v for k, v in all_agents.items() if k != removed_agent}
    results = []

    for item in data:
        print(f"\n  Processing: {item['id']}")

        # Round 1: Independent judgment
        round1 = {}
        for key, agent in active_agents.items():
            parts = []
            if item.get("speaker"):
                parts.append(f"Speaker: {item['speaker']}")
            if item.get("context"):
                parts.append(f"Context: {item['context']}")
            parts.append(f"Content: {item['content']}")
            formatted_news = "\n".join(parts)

            judgment = call_llm(
                system_prompt=agent["system_prompt"],
                user_message=f"Assess the accuracy of this claim: \n\n{formatted_news}"
            )
            round1[key] = judgment

        # Simplified decisions: Two Agent Vote
        judgments = [round1[k].get("judgment", "Uncertain") for k in round1]
        from collections import Counter
        final = Counter(judgments).most_common(1)[0][0]

        results.append({
            "news_id": item["id"],
            "ground_truth": item["label"],
            "predicted": final,
            "agent_judgments": round1
        })

    return results


def ablation_no_debate(data):
    """Combine independent votes from three specialists without debate."""
    print(f"\n{'='*60}")
    print(f"Ablation without debate (independent votes) ")
    print(f"{'='*60}")

    all_agents = {
        "A": {"name": "Fact checker", "system_prompt": AGENT_A_SYSTEM},
        "B": {"name": "Logic analyst", "system_prompt": AGENT_B_SYSTEM},
        "C": {"name": "Communication analyst", "system_prompt": AGENT_C_SYSTEM},
    }

    results = []

    for item in data:
        print(f"  Processing: {item['id']}...")

        round1 = {}
        for key, agent in all_agents.items():
            parts = []
            if item.get("speaker"):
                parts.append(f"Speaker: {item['speaker']}")
            if item.get("context"):
                parts.append(f"Context: {item['context']}")
            parts.append(f"Content: {item['content']}")
            formatted_news = "\n".join(parts)

            judgment = call_llm(
                system_prompt=agent["system_prompt"],
                user_message=f"Assess the accuracy of this claim: \n\n{formatted_news}"
            )
            round1[key] = judgment

        # Directly cast a vote, No debate
        judgments = [round1[k].get("judgment", "Uncertain") for k in round1]
        from collections import Counter
        final = Counter(judgments).most_common(1)[0][0]

        results.append({
            "news_id": item["id"],
            "ground_truth": item["label"],
            "predicted": final,
            "agent_judgments": round1
        })

    return results


def run_ablation_study(data=None):
    """Run the complete ablation study."""
    if data is None:
        data = SAMPLE_DATA

    all_ablation_results = {
        "experiment_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(data),
    }

    # Full debate (Control group)
    print("\n Control group: Full Multi-agent Debate")
    engine = DebateEngine()
    full_results = []
    for item in data:
        result = engine.run_debate(
            item["content"], item["id"],
            speaker=item.get("speaker", ""),
            context=item.get("context", ""),
        )
        result["ground_truth"] = item["label"]
        full_results.append(result)
    all_ablation_results["full_debate"] = full_results

    # Ablation 1: Remove agent A
    all_ablation_results["without_A"] = ablation_remove_agent(data, "A")

    # Ablation 2: Remove agent B
    all_ablation_results["without_B"] = ablation_remove_agent(data, "B")

    # Ablation 3: Remove agent C
    all_ablation_results["without_C"] = ablation_remove_agent(data, "C")

    # Ablation 4: Remove the debate cycle
    all_ablation_results["no_debate"] = ablation_no_debate(data)

    # Saves the results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(all_ablation_results, f"ablation_{timestamp}.json")

    # Prints a summary
    print("\n" + "="*60)
    print("Ablation summary")
    print("="*60)

    labels = LABELS

    for exp_name in ["full_debate", "without_A", "without_B", "without_C", "no_debate"]:
        exp_results = all_ablation_results[exp_name]
        total = len(exp_results)
        correct = 0

        predictions = []
        for item in exp_results:
            if exp_name == "full_debate":
                predicted = item.get("final_verdict", {}).get("final_verdict", "Uncertain")
                gt = item.get("ground_truth", "")
            else:
                predicted = item.get("predicted", "Uncertain")
                gt = item.get("ground_truth", "")

            if predicted not in labels:
                predicted = "Uncertain"

            if predicted == gt:
                correct += 1
            predictions.append((gt, predicted))

        accuracy = correct / total if total > 0 else 0

        macro_f1 = 0
        for label in labels:
            tp = sum(1 for g, p in predictions if g == label and p == label)
            fp = sum(1 for g, p in predictions if g != label and p == label)
            fn = sum(1 for g, p in predictions if g == label and p != label)

            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            macro_f1 += f1

        macro_f1 /= len(labels)

        print(f"  {exp_name:15s}: Accuracy={accuracy:.2%} ({correct}/{total})  Macro-F1={macro_f1:.2%}")

    return all_ablation_results


if __name__ == "__main__":
    run_ablation_study()
