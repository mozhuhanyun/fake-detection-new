# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent debate system for fake news detection. Three LLM-powered agents (Fact Checker, Logic Analyst, Credibility Advocate) analyze news content through structured debate rounds to classify it as True(true)/False(fake)/Uncertain(uncertain).

## Commands

```bash
# Quick demo (2 samples, verify pipeline works)
python demo.py

# Full comparison experiment (debate vs baselines on liar_3class_test, 10 samples)
python main.py

# Ablation study (remove agents / remove debate rounds)
python ablation_study.py
```

## Architecture

The system runs a 3-round debate pipeline per news item:

1. **Round 1** — Each agent independently judges the content from their perspective
2. **Round 2** — Agents read others' judgments and cross-examine, may revise
3. **Round 3** — A judge agent synthesizes all arguments into a final verdict

Key modules:
- `debate_engine.py` — `DebateEngine` (full 3-round debate) and `BaselineEngine` (single-model, majority-vote baselines)
- `prompts/agent_prompts.py` — System prompts for all 3 agents + debate/verdict templates
- `utils/llm_client.py` — Unified LLM caller supporting Qwen (dashscope), OpenAI, and OpenAI-compatible APIs. JSON parsing handles code fences and extracts the first `{...}` object.
- `config.py` — API provider, model name, temperature, label mappings

## Agent Roles

- **Agent A (Fact checker)** — Fact Checker: analyzes source credibility, verifiable claims, data accuracy. Outputs `red_flags` and `credibility_signals`.
- **Agent B (Logic analyst)** — Logic Analyst: checks internal consistency, logical fallacies, reasoning quality. Outputs `logic_issues` and `logic_strengths`.
- **Agent C (Probability advocates)** — Credibility Advocate: argues from the perspective that the information may be true, prevents over-skepticism. Outputs `truth_evidence`, `source_credibility`, `consistency_analysis`.

## Data

- `data/liar_3class_test.csv` — LIAR dataset (3-class: True/False/Uncertain), 1283 samples. Used by `main.py` (first 10 rows by default).
- `data/liar_3class_train.csv` / `data/liar_3class_val.csv` — Training and validation splits.
- `data/sample_data.py` — Small hand-crafted sample data for `demo.py`.
- CSV columns: `id, label, statement, subject, speaker, context, justification`
- CSV encoding: UTF-8 with BOM — must open with `encoding="utf-8-sig"`

## Configuration

Set `API_PROVIDER`, `API_KEY`, and `MODEL_NAME` in `config.py`. Supported providers: `qwen` (dashscope SDK), `openai`, `openai_compatible` (DeepSeek, Zhipu, etc.).

## Design Decisions

- Agent C was changed from "Communication analyst" (Communication Analyst) to "Probability advocates" (Credibility Advocate) to balance the debate — previously all three agents were skeptics, causing heavy bias toward "False".
- Agent A/B prompts use neutral classification framing ("The judgement is true/False/Which kind of doubt?") instead of fake-detection framing ("Whether or not to be false").
- Output schemas are symmetric: negative signal fields (red_flags, logic_issues) are paired with positive signal fields (credibility_signals, logic_strengths).
- The judge defaults to "Uncertain" when evidence is insufficient, and requires majority agreement + supporting evidence for "True" or "False" verdicts.
