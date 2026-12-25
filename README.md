# Multi-Agent Debate for Misinformation Detection

This project compares five inference protocols and a validation-based calibration procedure on LIAR. Predictions use three string labels, **True**, **False** and **Uncertain**. A claim can contain a verifiable detail while omitting a condition that changes the conclusion. The intermediate category captures this distinction.

## Quick start

Run commands in the project directory with Python 3.10 or later. The offline simulator requires no API key. In PowerShell, run

~~~powershell
$env:LLM_PROVIDER = "mock"
python check_config.py
python demo.py
python main.py --split test --limit 2 --methods single majority_vote debate asymmetric_debate asymmetric_debate_rubric
~~~

Mock predictions exercise the pipeline only. Exclude these records from performance comparisons. The command reference in EXPERIMENT_COMMANDS.md includes larger runs and diagnostics.

## Provider configuration

Configuration is resolved in config.py from environment variables and local_config.py. The local copy contains no API credential. Review the endpoint and model before sending data. An OpenAI-compatible API may be operated by a third party. Set the endpoint explicitly to match the intended provider. The examples below assume that the relevant key is available in the environment.

~~~powershell
python -m pip install openai
$env:LLM_PROVIDER = "openai_compatible"
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:LLM_MODEL = "gpt-5.4-mini"
python check_config.py
~~~

The OpenAI client reads OPENAI_API_KEY. For Qwen, set QWEN_API_KEY or DASHSCOPE_API_KEY and run

~~~powershell
python -m pip install dashscope
$env:LLM_PROVIDER = "qwen"
$env:LLM_MODEL = "qwen-plus"
python check_config.py
~~~

Keep credentials outside distributed files. A missing key raises an error in live mode. FAST_AGENT_MODE requests compact JSON. FAST_MAX_OUTPUT_TOKENS limits generated tokens per response, independently of context length. If a field is frequently truncated, increase the limit and check the raw responses. LLM_RETRY_ATTEMPTS controls retries. Reduce concurrency if requests time out.

## Data and source layout

- data/ contains the original LIAR files, prepared CSV files and a labeled demonstration set. The labels true and mostly-true map to True. False and pants-fire map to False. Half-true and barely-true map to Uncertain.
- main.py loads the requested split, selects records, dispatches methods, computes scores and writes timestamped output.
- prompts/agent_prompts.py supplies the role instructions and response schemas. debate_engine.py builds the discussion and aggregates judgments.
- utils/agent_skills.py extracts offline features. utils/llm_client.py handles model calls and parsing. utils/evaluation.py normalizes labels, aggregates votes and scores predictions.
- ablation_study.py removes an analyst or the discussion stage. summarize_results.py compares saved runs. calibrate_asymmetric.py learns and applies rules.
- results/ contains translated historical records. Numerical results refer to the original experiments. English prompts can change future model responses. Historical free-text translations are machine assisted and should be checked against the source before quotation.

## Evaluation design

The model sees the claim, speaker and context. The label and justification remain hidden. After inference, scoring uses the held-out label. Use the same split, limit, sampling mode and seed across methods. Match claim identifiers before interpreting a difference as a paired effect.

~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods single majority_vote debate asymmetric_debate asymmetric_debate_rubric --sample-workers 2
~~~

A limit of zero selects the entire split. Without random sampling, the loader takes the first records. A fixed seed controls sample selection. Provider updates, stochastic generation, retries and response parsing can still affect predictions. Begin with small runs and increase sample workers only after checking service stability.

## Inference methods

1. **single** requests a direct judgment, confidence and rationale.
2. **majority_vote** combines independent predictions without exchanging arguments. Repeated calls can share the same errors.
3. **debate** assigns fact checking, logical analysis and communication analysis to separate roles. Initial judgments are exchanged, revised and submitted to an adjudicator alongside a weighted vote.
4. **asymmetric_debate** records a neutral assessment before the proponent and critic develop their positions. Both revise their arguments. A deterministic recommendation and a structured rule inform the adjudicator.
5. **asymmetric_debate_rubric** retains the adjudicator output and uses a fixed rule for the reported prediction. Compare the original and revised labels to identify changes introduced by the rubric.

### Offline checks

The fact checker extracts key facts, identifies documents worth consulting and checks quantities, time periods and comparison bases. The logic analyst reconstructs inferences, searches for contradictions and tests the premises of a syllogism. The communication analyst identifies framing and emotional appeals, scores source attribution and assesses dissemination risk. These checks organize textual cues without retrieving external evidence. Strong rhetoric alone cannot establish falsity.

## Validation calibration

Run the same asymmetric protocol on separate validation and test samples.

~~~bash
python main.py --split val --limit 100 --sample-random --seed 42 --methods asymmetric_debate
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate
~~~

Replace the example paths below with the corresponding timestamped outputs.

~~~bash
python calibrate_asymmetric.py --train results/validation.json --test results/test.json
python calibrate_asymmetric.py --diagnose results/validation.json
~~~

The ordered pattern contains judge, programmatic, pro2 and con2. The default minimum support is two. A rule is applied when its modal validation share reaches 0.60. Otherwise a three-signal majority takes precedence, followed by the unique winner of class-specific voting. Each class uses the signal with the highest validation F1 for that class. If necessary, matching rebuttal labels resolve the case. Opposing labels with a confidence gap below 0.12 yield Uncertain. A wider gap favors the more confident side.

The output ending in _calibrated.json includes the original method, revised predictions, scores and calibration metadata. Diagnostic results fitted and evaluated on one file cannot serve as held-out evidence.

## Output and reproducibility

The runner preserves sample order after concurrent processing. The client handles JSON code fences and streamed response fragments. Inspect error fields and raw responses for parsing failures. A fallback prediction may reflect a formatting problem. Output files follow the pattern results/experiment_with_metrics_YYYYMMDD_HHMMSS.json. Review the method records, evaluation protocol, sampling metadata, metrics and visual_summary when present. Report accuracy, macro-F1, per-class precision, recall, F1, support and confusion matrices.

| Historical run suffix | Method | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| 20260617_152605 | Asymmetric debate | 58.00% | 56.52% |
| 20260617_163032 | Fixed rubric | 50.00% | 46.64% |
| 20260616_213119 | Calibration baseline | 50.00% | 49.60% |
| 20260616_213119_calibrated | Calibrated predictions | 60.00% | 58.27% |

Only the last two rows describe the paired calibration comparison. The raw asymmetric run has a different class distribution. Inspect the Uncertain category separately, since improvements in overall accuracy can mask systematic errors in this class. Preserve the exact configuration, sample identifiers and input filenames with any reported score. Exclude private credentials and demonstration records from shared results.
