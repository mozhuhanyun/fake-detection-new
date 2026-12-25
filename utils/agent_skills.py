"""Executable skills mounted on debate agents.

These are real code-level skills: each skill has a `run()` method and is mounted
to specific agents through `AGENT_SKILL_REGISTRY`. They only receive model-visible
fields and never read ground-truth labels or dataset justifications.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentSkill:
    """Base class for executable agent skills."""

    name: str
    description: str

    def run(self, text: str) -> dict:
        raise NotImplementedError


class ClaimExtractionSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Key fact extraction",
            description="Extract the central claim, quantities, dates and facts requiring verification.",
        )

    def run(self, text: str) -> dict:
        numbers = _extract_numbers(text)
        years = [value for value in numbers if re.fullmatch(r"(18|19|20)\d{2}", value)]
        entities = _extract_capitalized_phrases(text)
        return {
            "key_claim_candidate": _shorten(text),
            "numbers_or_dates": numbers[:12],
            "years": years[:8],
            "possible_entities": entities[:10],
        }


class SourceCueSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Reference leads",
            description="Identify attribution, authoritative records, weak sources and citation leads.",
        )

    def run(self, text: str) -> dict:
        source_cues = _find_terms(text, [
            "according to", "reported", "report", "study", "survey", "data",
            "official", "department", "agency", "politiFact".lower(), "says",
            "Reference", "Report", "Report", "Research", "Data", "Official", "Sector", "Institutions",
        ])
        weak_source_cues = _find_terms(text, [
            "rumor", "anonymous", "viral", "facebook", "twitter", "tweet",
            "It's been reported", "Web-based", "Anonymous", "Friends circle", "wechat group", "share",
        ])
        return {
            "source_cues": source_cues,
            "weak_source_cues": weak_source_cues,
            "traceback_questions": [
                "That sentence came from the original speech, Official documents or fact-check articles? ",
                "Whether the reference retains the time frame, Compare baseline and complete context? ",
            ],
        }


class DataValidationSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Data validation",
            description="Check units, denominators, dates, sample boundaries and statistical definitions.",
        )

    def run(self, text: str) -> dict:
        numbers = _extract_numbers(text)
        comparison_terms = _find_terms(text, [
            "more than", "less than", "double", "half", "increase", "decrease",
            "Over", "Less", "Double", "Half", "Increase", "Reduction",
        ])
        warnings = []
        if numbers:
            warnings.append("Check the period, statistical definition and geographic scope of each quantity.")
        if comparison_terms:
            warnings.append("Verify the baseline or denominator.")
        if not warnings:
            warnings.append("No obvious numerical inconsistencies detected.")
        return {
            "numbers_or_dates": numbers[:12],
            "comparison_terms": comparison_terms,
            "data_quality_warnings": warnings,
        }


class LogicDeductionSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Logical inference",
            description="Identify premises, inference types and conclusions.",
        )

    def run(self, text: str) -> dict:
        causal_terms = _find_terms(text, [
            "because", "therefore", "caused", "leads to", "due to", "so that",
            "because", "causes", "therefore", "therefore", "Cause",
        ])
        hedge_terms = _find_terms(text, [
            "may", "might", "likely", "probably", "alleged", "possible",
            "may", "Probably", "Projected", "Allegedly", "Suspected",
        ])
        return {
            "claim": _shorten(text),
            "causal_terms": causal_terms,
            "hedge_terms": hedge_terms,
            "deduction_prompt": "Separate premises, reasoning and conclusions. Test whether the premises support each conclusion.",
        }


class ContradictionDetectionSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Contradiction detection",
            description="Check universal claims, timelines, inconsistent definitions and comparison bases.",
        )

    def run(self, text: str) -> dict:
        absolute_terms = _find_terms(text, [
            "all", "none", "never", "always", "nothing", "only", "must",
            "every", "literally", "all", "All of it", "Never", "Forever", "Definitely",
            "necessarily", "Totally", "Nothing", "The only one",
        ])
        comparison_terms = _find_terms(text, [
            "more than", "less than", "double", "half", "increase", "decrease",
            "Over", "Less", "Double", "Half", "Increase", "Reduction",
        ])
        issues = []
        if absolute_terms:
            issues.append("Test universal statements for exceptions.")
        if comparison_terms:
            issues.append("Verify the comparison period and baseline.")
        if not issues:
            issues.append("No formal contradiction detected. Check the factual evidence.")
        return {
            "absolute_terms": absolute_terms,
            "comparison_terms": comparison_terms,
            "possible_logic_issues": issues,
        }


class SyllogismSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Syllogistic reasoning",
            description="Test whether the conclusion follows from the major and minor premises.",
        )

    def run(self, text: str) -> dict:
        return {
            "major_premise": "General rules need to be clear from declarations or common sense. ",
            "minor_premise": "The statement provides specific facts or cases. ",
            "conclusion": _shorten(text),
            "checklist": [
                "Whether the conclusions go beyond what is warranted is supported? ",
                "Whether some facts are being applied to the overall conclusion? ",
                "Whether or not to confuse factual and value judgements? ",
            ],
        }


class PublicOpinionFeatureSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Dissemination features",
            description="Identify emotional appeals, fear, sensational headlines and requests to share.",
        )

    def run(self, text: str) -> dict:
        return {
            "emotional_terms": _find_terms(text, [
                "shocking", "scam", "criminal", "fraud", "waste", "disaster",
                "outrage", "urgent", "explosion", "shocking", "Liar", "Crime", "Corruption",
                "Emergency", "Amazing", "Catastrophe", "Anger",
            ]),
            "share_or_viral_terms": _find_terms(text, [
                "share", "retweet", "viral", "forward", "share", "Proliferation", "Look",
            ]),
        }


class SourceCredibilityScoreSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Source credibility scoring",
            description="Assess source clarity, authority and traceability.",
        )

    def run(self, text: str) -> dict:
        credibility_terms = _find_terms(text, [
            "official", "data", "report", "according to", "study", "survey",
            "Official", "Data", "Report", "Research", "Investigation", "Source",
        ])
        weak_source_terms = _find_terms(text, [
            "anonymous", "rumor", "someone said", "facebook", "tweet",
            "Anonymous", "Web-based", "It's been reported", "Friends circle", "wechat group",
        ])
        score = 2 + min(len(credibility_terms), 2) - min(len(weak_source_terms), 2)
        score = max(0, min(4, score))
        if score >= 3:
            level = "High/Moderate"
        elif score == 2:
            level = "Moderate"
        else:
            level = "Low"
        return {
            "credibility_terms": credibility_terms,
            "weak_source_terms": weak_source_terms,
            "source_credibility_level": level,
            "score_0_to_4": score,
        }


class SpreadRiskSkill(AgentSkill):
    def __init__(self):
        super().__init__(
            name="Dissemination risk",
            description="Estimate dissemination risk on a scale from 0 to 5 using framing and attribution.",
        )

    def run(self, text: str) -> dict:
        emotional_terms = _find_terms(text, [
            "shocking", "scam", "criminal", "fraud", "waste", "disaster",
            "outrage", "urgent", "explosion", "shocking", "Liar", "Crime", "Corruption",
            "Emergency", "Amazing", "Catastrophe", "Anger",
        ])
        share_terms = _find_terms(text, [
            "share", "retweet", "viral", "forward", "share", "Proliferation", "Look",
        ])
        weak_source_terms = _find_terms(text, [
            "anonymous", "rumor", "someone said", "facebook", "tweet",
            "Anonymous", "Web-based", "It's been reported", "Friends circle", "wechat group",
        ])
        credibility_terms = _find_terms(text, [
            "official", "data", "report", "according to", "study", "survey",
            "Official", "Data", "Report", "Research", "Investigation", "Source",
        ])
        risk_score = 0
        risk_score += min(len(emotional_terms), 3)
        risk_score += min(len(share_terms), 2)
        risk_score += min(len(weak_source_terms), 2)
        risk_score -= min(len(credibility_terms), 2)
        risk_score = max(0, min(5, risk_score))
        return {
            "risk_score_0_to_5": risk_score,
            "interpretation": "The risk of transmission can only be used as an aid signal, does not independently establish veracity. ",
        }


AGENT_SKILL_REGISTRY: dict[str, list[AgentSkill]] = {
    "A": [
        ClaimExtractionSkill(),
        SourceCueSkill(),
        DataValidationSkill(),
    ],
    "B": [
        LogicDeductionSkill(),
        ContradictionDetectionSkill(),
        SyllogismSkill(),
    ],
    "C": [
        PublicOpinionFeatureSkill(),
        SourceCredibilityScoreSkill(),
        SpreadRiskSkill(),
    ],
}


def run_agent_skills(agent_key: str, text: str) -> dict:
    """Execute all mounted skills for an agent and return structured outputs."""
    outputs = []
    for skill in AGENT_SKILL_REGISTRY.get(agent_key, []):
        try:
            output = skill.run(text)
            status = "ok"
        except Exception as exc:
            output = {"error": str(exc)}
            status = "error"
        outputs.append({
            "skill_name": skill.name,
            "description": skill.description,
            "status": status,
            "output": output,
        })

    return {
        "agent_key": agent_key,
        "mounted_skills": [skill.name for skill in AGENT_SKILL_REGISTRY.get(agent_key, [])],
        "skill_outputs": outputs,
    }


def format_agent_skill_report(report: dict) -> str:
    """Format structured skill outputs for LLM prompts."""
    return json.dumps(report, ensure_ascii=False, indent=2)


def build_agent_skill_report(agent_key: str, text: str) -> str:
    """Backward-compatible helper used by older code paths."""
    return format_agent_skill_report(run_agent_skills(agent_key, text))


def _extract_numbers(text: str) -> list[str]:
    pattern = r"(?<!\w)(?:\$?\d+(?:,\d{3})*(?:\.\d+)?%?|\d+(?:\.\d+)?\s?(?:million|billion|thousand|ten thousand|hundred million|thousand|hundred))(?!\w)"
    values = [match.group(0).strip() for match in re.finditer(pattern, text, flags=re.IGNORECASE)]
    return _unique(values)


def _extract_capitalized_phrases(text: str) -> list[str]:
    values = re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}\b", text)
    return _unique(values)


def _find_terms(text: str, terms: list[str]) -> list[str]:
    lowered = text.lower()
    found = []
    for term in terms:
        if term.lower() in lowered:
            found.append(term)
    return _unique(found)


def _unique(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _shorten(text: str, limit: int = 180) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "..."
