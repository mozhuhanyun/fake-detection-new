"""Demonstrate the debate pipeline on labeled examples."""
import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from debate_engine import DebateEngine
from data.sample_data import SAMPLE_DATA


def demo():
    """Quick demo: With 1 A fake news and 1 True test"""
    print("="*60)
    print("Multi-agent misinformation detection - Quick demo")
    print("="*60)
    print("\n Verify the provider settings before live inference.\n")

    engine = DebateEngine()

    # Select one example per class.
    demo_data = [
        SAMPLE_DATA[0],   # fake_001: The Earth is a rumour
        SAMPLE_DATA[3],   # real_001: GDP Data
        SAMPLE_DATA[10],  # uncertain_001: Questioned news
    ]

    for item in demo_data:
        print(f"\n{'#'*60}")
        print(f"Example: {item['id']} | Reference label: {item['label']}")
        print(f"Content: {item['content'][:80]}...")
        print(f"{'#'*60}")

        result = engine.run_debate(
            news_content=item["content"],
            news_id=item["id"]
        )

        # Prints the detailed results
        print(f"\n{'*'*40}")
        print("The results of the debate are summarized:")
        print(f"  Reference label: {item['label']}")
        print(f"  Model judgment: {result['final_verdict'].get('final_verdict', 'Unknown')}")
        print(f"  Confidence:   {result['final_verdict'].get('confidence', 0)}")
        print(f"  Rationale: {result['final_verdict'].get('summary', '')}")
        print(f"{'*'*40}")

    print("\n Demo complete. Run main.py for an experiment. ")


if __name__ == "__main__":
    demo()
