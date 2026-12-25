# Experiment commands

Run commands from the project root. Check the provider before submitting requests. Replace validation.json, test.json and run.json with the corresponding saved filenames.

## Configuration and help

~~~bash
python check_config.py
~~~


~~~bash
python main.py --help
~~~


~~~bash
python calibrate_asymmetric.py --help
~~~
## Small runs

~~~bash
python main.py --split test --limit 10 --methods asymmetric_debate --sample-workers 2
~~~


~~~bash
python main.py --split test --limit 10 --methods debate asymmetric_debate single majority_vote --sample-workers 2
~~~
## Sequential and random samples, rubric comparisons and larger runs

~~~bash
python main.py --split test --limit 100 --methods asymmetric_debate --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate_rubric --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate asymmetric_debate_rubric --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 1000 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~
## Individual baselines and joint comparison

~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods single --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods debate --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods majority_vote --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods debate asymmetric_debate single majority_vote --sample-workers 10
~~~
## Fit on validation or training records and evaluate on test records

~~~bash
python main.py --split val --limit 100 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~


~~~bash
python main.py --split train --limit 100 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~
List the outputs with Get-ChildItem results. The calibration script saves a file ending in _calibrated.json.

~~~bash
python calibrate_asymmetric.py --train results\validation.json --test results\test.json
~~~


~~~bash
python calibrate_asymmetric.py --train results\experiment_with_metrics_20260617_025457.json --test results\experiment_with_metrics_20260617_030542.json
~~~
## Lower the minimum pattern support for exploratory analysis

~~~bash
python calibrate_asymmetric.py --train results\validation.json --test results\test.json --min-count 1
~~~


~~~bash
python calibrate_asymmetric.py --train results\validation.json --test results\test.json --output results\my_calibrated_result.json
~~~

## Diagnose a saved run without fitting a production rule


~~~bash
python calibrate_asymmetric.py --diagnose results\run.json
~~~


~~~bash
python calibrate_asymmetric.py --diagnose results\experiment_with_metrics_20260617_030542.json
~~~

## Reproduce a sample across methods


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods asymmetric_debate --sample-workers 10
~~~


~~~bash
python main.py --split test --limit 100 --sample-random --seed 42 --methods single --sample-workers 10
~~~

Match split, limit, sampling mode and seed. Check claim identifiers before comparing methods.
