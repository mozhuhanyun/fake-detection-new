"""Run symmetric and asymmetric deliberation and aggregate structured judgments."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# Adds a root directory to the path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.llm_client import call_llm
from prompts.agent_prompts import (
    AGENT_A_SYSTEM, AGENT_B_SYSTEM, AGENT_C_SYSTEM,
    ASYMMETRIC_CON_SYSTEM, ASYMMETRIC_JUDGE_PROMPT,
    ASYMMETRIC_NEUTRAL_SYSTEM, ASYMMETRIC_PRO_SYSTEM, ASYMMETRIC_REBUTTAL_PROMPT,
    DEBATE_PROMPT_TEMPLATE, FINAL_VERDICT_PROMPT
)
from config import RESULTS_DIR, RETRY_BASE_SLEEP_SECONDS
from utils.agent_skills import build_agent_skill_report
from utils.evaluation import confidence_weighted_vote, normalize_label, safe_confidence


def _run_parallel(tasks):
    """Execute independent requests concurrently and restore task order."""
    if len(tasks) <= 1:
        return {key: fn() for key, fn in tasks}

    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = {key: executor.submit(fn) for key, fn in tasks}
        return {key: futures[key].result() for key, _ in tasks}


def _strength_rank(value: object) -> int:
    text = str(value or "").strip().title()
    if "Strong" in text:
        return 3
    if "Moderate" in text:
        return 2
    if "Weak" in text:
        return 1
    return 0


def _asymmetric_rule_suggestion(
    neutral: dict,
    pro_rebuttal: dict,
    con_rebuttal: dict,
    weighted_label: str,
    weighted_scores: dict,
) -> dict:
    neutral_label = normalize_label(neutral.get("judgment"))
    pro_label = normalize_label(pro_rebuttal.get("revised_judgment"))
    con_label = normalize_label(con_rebuttal.get("revised_judgment"))
    neutral_conf = safe_confidence(neutral.get("confidence"))
    pro_conf = safe_confidence(pro_rebuttal.get("revised_confidence"))
    con_conf = safe_confidence(con_rebuttal.get("revised_confidence"))
    pro_strength = _strength_rank(pro_rebuttal.get("support_strength"))
    con_strength = _strength_rank(
        con_rebuttal.get("challenge_strength")
        or con_rebuttal.get("opponent_evidence_strength")
    )

    labels = [neutral_label, pro_label, con_label]
    if labels.count("True") >= 2 and con_strength <= 1:
        label = "True"
        reason = "Most assessments support the claim and the objection is weak."
    elif labels.count("False") >= 2 and con_strength >= 2:
        label = "False"
        reason = "At least two signals indicate False and the challenge is moderate or strong."
    elif neutral_label == pro_label and neutral_label != "Uncertain" and con_strength <= 2:
        label = neutral_label
        reason = "The neutral assessment agrees with the proponent. The objection does not overturn the main claim."
    elif con_label == "False" and con_strength >= 2 and con_conf >= 0.68:
        label = "False"
        reason = "The critic identifies a material error or misleading implication with high confidence."
    elif neutral_label == "True" and pro_label == "True" and con_label == "Uncertain":
        label = "True"
        reason = "The neutral assessment and proponent agree on True. The critic supplies no decisive counterevidence."
    elif weighted_label != "Uncertain" and max(weighted_scores.values() or [0]) >= 0.7:
        label = weighted_label
        reason = "The weighted vote strongly favors a definitive label."
    else:
        label = "Uncertain"
        reason = "Signals conflict or a material qualification affects the central claim."

    return {
        "neutral_label": neutral_label,
        "neutral_confidence": neutral_conf,
        "pro_label": pro_label,
        "pro_confidence": pro_conf,
        "pro_strength_rank": pro_strength,
        "con_label": con_label,
        "con_confidence": con_conf,
        "con_strength_rank": con_strength,
        "rule_label": label,
        "rule_reason": reason,
        "weighted_vote_label": weighted_label,
        "weighted_scores": weighted_scores,
    }


class DebateEngine:
    """Coordinate specialist assessments and adjudication."""

    def __init__(self):
        self.agents = {
            "A": {"name": "Fact checker", "system_prompt": AGENT_A_SYSTEM},
            "B": {"name": "Logic analyst", "system_prompt": AGENT_B_SYSTEM},
            "C": {"name": "Communication analyst", "system_prompt": AGENT_C_SYSTEM},
        }

    def run_debate(self, news_content: str, news_id: str = "", speaker: str = "", context: str = "") -> dict:
        """Run all rounds and retain intermediate assessments."""
        print(f"\n{'='*60}")
        print(f"Starting debate | News ID: {news_id}")
        print(f"{'='*60}")

        # Constructs the information description that contains the context
        parts = []
        if speaker:
            parts.append(f"Speaker: {speaker}")
        if context:
            parts.append(f"Context: {context}")
        parts.append(f"Content: {news_content}")
        formatted_news = "\n".join(parts)

        result = {
            "news_id": news_id,
            "news_content": news_content,
            "agent_skill_reports": {},
            "round1": {},
            "round2": {},
            "final_verdict": {},
        }

        for agent_key in self.agents:
            result["agent_skill_reports"][agent_key] = build_agent_skill_report(agent_key, formatted_news)

        # === Round 1: Independent judgment ===
        print("\n--- Round 1: Independent judgment ---")
        round1_tasks = []
        for agent_key, agent_info in self.agents.items():
            print(f"  Agent {agent_key} ({agent_info['name']}) Analyzing...")
            round1_tasks.append((
                agent_key,
                lambda agent_key=agent_key, agent_info=agent_info: call_llm(
                    system_prompt=agent_info["system_prompt"],
                    user_message=(
                        f"Assess the accuracy of this claim: \n\n{formatted_news}\n\n"
                        f"Consider the following offline checks: \n"
                        f"{result['agent_skill_reports'][agent_key]}"
                    )
                ),
            ))

        for agent_key, judgment in _run_parallel(round1_tasks).items():
            result["round1"][agent_key] = judgment
            verdict = normalize_label(judgment.get("judgment", "Unknown"))
            confidence = safe_confidence(judgment.get("confidence", 0))
            print(f"    Judgement: {verdict} | Confidence: {confidence}")

        # === Round 2: Cross-examination ===
        print("\n--- Round 2: Cross-examination ---")
        round2_tasks = []
        for agent_key, agent_info in self.agents.items():
            other_keys = [k for k in self.agents if k != agent_key]
            other_judgments_text = "\n\n".join([
                f"[{self.agents[k]['name']} initial judgment]:\n{json.dumps(result['round1'][k], ensure_ascii=False, indent=2)}"
                for k in other_keys
            ])

            debate_prompt = DEBATE_PROMPT_TEMPLATE.format(
                agent_role=agent_info["name"],
                news_content=(
                    f"{formatted_news}\n\n"
                    f"Offline checks: \n{result['agent_skill_reports'][agent_key]}"
                ),
                own_judgment=json.dumps(result["round1"][agent_key], ensure_ascii=False, indent=2),
                other_judgments=other_judgments_text,
                agent_name=agent_info["name"]
            )

            print(f"  Agent {agent_key} ({agent_info['name']}) Reviewing arguments...")
            round2_tasks.append((
                agent_key,
                lambda agent_info=agent_info, debate_prompt=debate_prompt: call_llm(
                    system_prompt=agent_info["system_prompt"],
                    user_message=debate_prompt
                ),
            ))

        for agent_key, debate_result in _run_parallel(round2_tasks).items():
            result["round2"][agent_key] = debate_result
            revised = normalize_label(debate_result.get("revised_judgment", "Unknown"))
            confidence = safe_confidence(debate_result.get("revised_confidence", 0))
            print(f"    Revised judgment: {revised} | Confidence: {confidence}")

        # === Round 3: Final verdict ===
        print("\n--- Round 3: Final verdict ---")
        aggregate_input = [
            result["round2"][agent_key]
            for agent_key in self.agents
        ]
        aggregated_label, weighted_scores = confidence_weighted_vote(
            aggregate_input,
            label_key="revised_judgment",
            confidence_key="revised_confidence",
        )
        aggregate_suggestion = {
            "weighted_vote_label": aggregated_label,
            "weighted_scores": weighted_scores,
        }

        all_judgments_text = "\n\n".join([
            f"[{self.agents[k]['name']} final judgment]:\n{json.dumps(result['round2'][k], ensure_ascii=False, indent=2)}"
            for k in self.agents
        ])

        verdict_prompt = FINAL_VERDICT_PROMPT.format(
            news_content=formatted_news,
            all_final_judgments=all_judgments_text,
            aggregate_suggestion=json.dumps(aggregate_suggestion, ensure_ascii=False, indent=2),
        )

        final = call_llm(
            system_prompt="Adjudicate the competing arguments in English. Compare True, False and Uncertain. Consider material omissions, statistical errors, contradictions and misleading claims.",
            user_message=verdict_prompt
        )
        final["programmatic_verdict"] = aggregated_label
        final["weighted_scores"] = weighted_scores
        final["final_verdict"] = normalize_label(final.get("final_verdict", aggregated_label))
        final["confidence"] = safe_confidence(final.get("confidence", max(weighted_scores.values()) / 3 if weighted_scores else 0.5))

        if final["final_verdict"] != aggregated_label:
            final["judge_override_note"] = "The output of the decision model is different from the weighted voting of the procedure, The experimental evaluation uses a model of judgement output. "
        result["final_verdict"] = final

        verdict = final.get("final_verdict", aggregated_label)
        confidence = final.get("confidence", 0)
        print(f"\n  Final verdict: {verdict} | Confidence: {confidence}")
        print(f"  Weighted vote: {aggregated_label} | Score: {weighted_scores}")
        print(f"  Rationale: {final.get('summary', '')}")

        return result


class BaselineEngine:
    """Direct classification baseline."""

    def run_single(self, news_content: str, news_id: str = "", speaker: str = "", context: str = "") -> dict:
        """Classify one claim without debate."""
        prompt = """Classify the central claim. Return strict JSON in English with judgment (True, False or Uncertain as a string), confidence (a number from 0 to 1) and reasoning (a concise explanation)."""

        parts = []
        if speaker:
            parts.append(f"Speaker: {speaker}")
        if context:
            parts.append(f"Context: {context}")
        parts.append(f"Content: {news_content}")
        formatted_news = "\n".join(parts)

        result = call_llm(
            system_prompt=prompt,
            user_message=f"Assess the accuracy of this claim: \n\n{formatted_news}"
        )
        return {
            "news_id": news_id,
            "news_content": news_content,
            "method": "single_model",
            "result": result
        }

    def run_majority_vote(self, news_content: str, news_id: str = "", speaker: str = "", context: str = "") -> dict:
        """Collect independent votes without interaction."""
        prompt = """Classify the central claim. Return strict JSON in English with judgment (True, False or Uncertain as a string), confidence (a number from 0 to 1) and reasoning (a concise explanation)."""

        parts = []
        if speaker:
            parts.append(f"Speaker: {speaker}")
        if context:
            parts.append(f"Context: {context}")
        parts.append(f"Content: {news_content}")
        formatted_news = "\n".join(parts)

        vote_tasks = [
            (
                f"vote_{i}",
                lambda prompt=prompt, formatted_news=formatted_news, i=i: (
                    time.sleep(RETRY_BASE_SLEEP_SECONDS * i) if i > 0 else None,
                    call_llm(
                        system_prompt=prompt,
                        user_message=f"Assess the accuracy of this claim: \n\n{formatted_news}"
                    )
                )[1],
            )
            for i in range(3)
        ]
        votes = list(_run_parallel(vote_tasks).values())

        judgments = [normalize_label(v.get("judgment", "Uncertain")) for v in votes]
        from collections import Counter
        majority = Counter(judgments).most_common(1)[0][0]

        return {
            "news_id": news_id,
            "news_content": news_content,
            "method": "majority_vote",
            "individual_votes": votes,
            "final_judgment": majority
        }


class AsymmetricDebateEngine:
    """Run neutral assessment, advocacy, criticism, rebuttal and adjudication."""

    def run_debate(self, news_content: str, news_id: str = "", speaker: str = "", context: str = "") -> dict:
        print(f"\n{'='*60}")
        print(f"An asymmetric debate is initiated | News ID: {news_id}")
        print(f"{'='*60}")

        parts = []
        if speaker:
            parts.append(f"Speaker: {speaker}")
        if context:
            parts.append(f"Context: {context}")
        parts.append(f"Content: {news_content}")
        formatted_news = "\n".join(parts)

        result = {
            "news_id": news_id,
            "news_content": news_content,
            "neutral_initial": {},
            "round1": {},
            "round2": {},
            "final_verdict": {},
        }

        print("\n--- Round 0: Neutral assessment ---")
        neutral = call_llm(
            system_prompt=ASYMMETRIC_NEUTRAL_SYSTEM,
            user_message=f"Assess the following claim independently: \n\n{formatted_news}",
        )
        result["neutral_initial"] = neutral
        print(f"  Neutral assessment: {normalize_label(neutral.get('judgment'))} | Confidence: {safe_confidence(neutral.get('confidence'))}")

        print("\n--- Round 1: Position-based argument ---")
        round1_outputs = _run_parallel([
            (
                "pro",
                lambda: call_llm(
                    system_prompt=ASYMMETRIC_PRO_SYSTEM,
                    user_message=(
                        f"Develop the case for the claim: \n\n{formatted_news}\n\n"
                        f"Use the neutral assessment as context and independently justify support: \n"
                        f"{json.dumps(neutral, ensure_ascii=False, indent=2)}"
                    ),
                ),
            ),
            (
                "con",
                lambda: call_llm(
                    system_prompt=ASYMMETRIC_CON_SYSTEM,
                    user_message=(
                        f"Examine the claim critically: \n\n{formatted_news}\n\n"
                        f"Use the neutral assessment as context and independently identify misleading elements: \n"
                        f"{json.dumps(neutral, ensure_ascii=False, indent=2)}"
                    ),
                ),
            ),
        ])
        pro = round1_outputs["pro"]
        con = round1_outputs["con"]
        result["round1"]["pro"] = pro
        result["round1"]["con"] = con
        print(f"  Proponent: {normalize_label(pro.get('pro_judgment'))} | Confidence: {safe_confidence(pro.get('confidence'))}")
        print(f"  Critic: {normalize_label(con.get('con_judgment'))} | Confidence: {safe_confidence(con.get('confidence'))}")

        print("\n--- Round 2: Both sides countered ---")
        round2_outputs = _run_parallel([
            (
                "pro",
                lambda: call_llm(
                    system_prompt=ASYMMETRIC_PRO_SYSTEM,
                    user_message=ASYMMETRIC_REBUTTAL_PROMPT.format(
                        news_content=formatted_news,
                        own_argument=json.dumps(pro, ensure_ascii=False, indent=2),
                        opponent_argument=json.dumps(con, ensure_ascii=False, indent=2),
                        agent_name="Proponent",
                    ),
                ),
            ),
            (
                "con",
                lambda: call_llm(
                    system_prompt=ASYMMETRIC_CON_SYSTEM,
                    user_message=ASYMMETRIC_REBUTTAL_PROMPT.format(
                        news_content=formatted_news,
                        own_argument=json.dumps(con, ensure_ascii=False, indent=2),
                        opponent_argument=json.dumps(pro, ensure_ascii=False, indent=2),
                        agent_name="Critic",
                    ),
                ),
            ),
        ])
        pro_rebuttal = round2_outputs["pro"]
        con_rebuttal = round2_outputs["con"]
        result["round2"]["pro"] = pro_rebuttal
        result["round2"]["con"] = con_rebuttal
        print(f"  Supporter amendments: {normalize_label(pro_rebuttal.get('revised_judgment'))} | Confidence: {safe_confidence(pro_rebuttal.get('revised_confidence'))}")
        print(f"  Challenger amendments: {normalize_label(con_rebuttal.get('revised_judgment'))} | Confidence: {safe_confidence(con_rebuttal.get('revised_confidence'))}")

        print("\n--- Round 3: Asymmetric award ---")
        aggregate_input = [pro_rebuttal, con_rebuttal]
        aggregated_label, weighted_scores = confidence_weighted_vote(
            aggregate_input,
            label_key="revised_judgment",
            confidence_key="revised_confidence",
        )
        rule_suggestion = _asymmetric_rule_suggestion(
            neutral,
            pro_rebuttal,
            con_rebuttal,
            aggregated_label,
            weighted_scores,
        )
        aggregate_suggestion = {
            "weighted_vote_label": aggregated_label,
            "weighted_scores": weighted_scores,
            "structured_rule_suggestion": rule_suggestion,
            "decision_hint": (
                "Keep Uncertain only when context, scope, missing-condition, or denominator issues affect "
                "the core conclusion but do not clearly make it false."
                if aggregated_label == "Uncertain"
                else f"Programmatic suggestion leans toward {aggregated_label}."
            ),
        }

        final = call_llm(
            system_prompt=(
                "Adjudicate the neutral, supporting and critical positions in English. Prioritize the structured recommendation. Explain contradictions that justify any departure. Lack of external access alone does not imply uncertainty. A weak objection is not strong counterevidence."


            ),
            user_message=ASYMMETRIC_JUDGE_PROMPT.format(
                news_content=(
                    f"{formatted_news}\n\n"
                    f"Neutral assessment: \n{json.dumps(neutral, ensure_ascii=False, indent=2)}"
                ),
                pro_final=json.dumps(pro_rebuttal, ensure_ascii=False, indent=2),
                con_final=json.dumps(con_rebuttal, ensure_ascii=False, indent=2),
                aggregate_suggestion=json.dumps(aggregate_suggestion, ensure_ascii=False, indent=2),
            ),
        )
        final["programmatic_verdict"] = aggregated_label
        final["rule_based_verdict"] = rule_suggestion["rule_label"]
        final["rule_suggestion"] = rule_suggestion
        final["weighted_scores"] = weighted_scores
        final["final_verdict"] = normalize_label(final.get("final_verdict", aggregated_label))
        final["confidence"] = safe_confidence(final.get("confidence", max(weighted_scores.values()) / 2 if weighted_scores else 0.5))
        result["final_verdict"] = final

        print(f"  Final verdict: {final['final_verdict']} | Confidence: {final['confidence']}")
        print(f"  Rationale: {final.get('summary', '')}")

        return result


class AsymmetricRubricDebateEngine(AsymmetricDebateEngine):
    """Apply the fixed rubric while retaining the original judge output."""

    def run_debate(self, news_content: str, news_id: str = "", speaker: str = "", context: str = "") -> dict:
        result = super().run_debate(news_content, news_id, speaker, context)
        final = result.get("final_verdict", {})
        rule_suggestion = final.get("rule_suggestion", {})

        rubric = self._build_rubric(result)
        final["rubric"] = rubric
        final["rubric_verdict"] = rubric["rubric_verdict"]
        final["judge_model_verdict"] = final.get("final_verdict")
        final["judge_model_confidence"] = final.get("confidence")

        # Rubric version keeps judge output for analysis, but evaluates the
        # explicit rubric verdict as the method's final prediction.
        final["final_verdict"] = rubric["rubric_verdict"]
        final["confidence"] = rubric["rubric_confidence"]
        final["decision_source"] = "rubric_postprocess"
        final["rubric_reference_rule"] = rule_suggestion.get("rule_label")
        result["final_verdict"] = final

        print(f"  Rubric Ruling: {final['final_verdict']} | Confidence: {final['confidence']}")
        return result

    def _build_rubric(self, result: dict) -> dict:
        neutral = result.get("neutral_initial", {})
        pro2 = result.get("round2", {}).get("pro", {})
        con2 = result.get("round2", {}).get("con", {})
        final = result.get("final_verdict", {})

        neutral_label = normalize_label(neutral.get("judgment"))
        pro_label = normalize_label(pro2.get("revised_judgment"))
        con_label = normalize_label(con2.get("revised_judgment"))
        judge_label = normalize_label(final.get("final_verdict"))
        programmatic_label = normalize_label(final.get("programmatic_verdict"))
        rule_label = normalize_label(final.get("rule_based_verdict"))

        labels = [neutral_label, pro_label, con_label, judge_label, programmatic_label, rule_label]
        truth_support_score = min(3, labels.count("True"))
        false_evidence_score = min(3, labels.count("False"))
        uncertainty_score = min(3, labels.count("Uncertain"))

        if false_evidence_score >= 3:
            verdict = "False"
            reason = "Several stages identify false or seriously misleading content."
        elif truth_support_score >= 3 and false_evidence_score <= 1:
            verdict = "True"
            reason = "Most stages support the claim and counterevidence is insufficient."
        elif uncertainty_score >= 3:
            verdict = "Uncertain"
            reason = "Several stages identify insufficient evidence or ambiguity."
        elif judge_label != "Uncertain":
            verdict = judge_label
            reason = "No strong rubric rule applies. Retain the definitive judgment."
        else:
            verdict = programmatic_label
            reason = "The judge is uncertain. Use the programmatic recommendation."

        confidence_base = max(
            safe_confidence(neutral.get("confidence")),
            safe_confidence(pro2.get("revised_confidence")),
            safe_confidence(con2.get("revised_confidence")),
            safe_confidence(final.get("confidence")),
        )
        agreement = labels.count(verdict) / len(labels)
        confidence = round(max(0.5, min(0.95, 0.45 + agreement * 0.35 + confidence_base * 0.2)), 2)

        return {
            "truth_support_score": truth_support_score,
            "false_evidence_score": false_evidence_score,
            "uncertainty_score": uncertainty_score,
            "rubric_verdict": verdict,
            "rubric_confidence": confidence,
            "rubric_reason": reason,
            "signals": {
                "neutral": neutral_label,
                "pro2": pro_label,
                "con2": con_label,
                "judge": judge_label,
                "programmatic": programmatic_label,
                "rule": rule_label,
            },
        }


def save_results(results: list, filename: str):
    """Write the experiment record to JSON."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    filepath = os.path.join(RESULTS_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n The results have been saved: {filepath}")
