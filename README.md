# Fraud risk scoring under a daily card-review budget

Which 100 cards should an analyst investigate today if confirmed fraud reports arrive a week late? This Python and scikit-learn pipeline scores simulated transactions, ranks distinct cards at day close and waits for labels to mature before evaluating each queue.

Adding terminal history and switching from logistic regression to gradient boosting raised **card Precision@100 from 5.14% to 13.14%** over 28 simulated days. Each model had the same daily review budget.

[Feature and model code](fraudrisk/core.py) · [Daily batch jobs](fraudrisk/batch.py) · [Daily results](results/forward_v1/final/daily_metrics.csv) · [Reproduce the experiments](#reproduce-the-experiments)

[中文基线教程：从一笔交易到每天的审核名单](README.zh-CN.md)

## Forward evaluation

The highest-scoring eligible transaction represents each card. A hit means that a reviewed card had **at least one fraudulent transaction that day**. The same card can contribute a hit on multiple days.

On **267,908 simulated transactions** across two forward windows, histogram gradient boosting (R3) identified **368 fraud-positive card-days**, compared with **144** for logistic regression with card spending history (R1). Each strategy used the same 2,800 review slots. R3 found more fraud-positive cards on all 28 days.

| Scoring window, 2018 | Transactions | Amount rule (R0) hits | R1 hits | R3 hits | R3 − R1 | Additional hits/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| July 22–Aug 4 | 134,020 | 73 | 86 | 202 | +116 | +8.29 |
| Aug 5–18 | 133,888 | 51 | 58 | 166 | +108 | +7.71 |
| **Combined** | **267,908** | **124** | **144** | **368** | **+224** | **+8.00** |

Of the 516 eligible fraud-positive card-days, R1 covered 27.91% and R3 covered 71.32%. All labels from the last scoring day, August 18, were available by August 26 at midnight. [Per-day counts and denominators](results/forward_v1/final/daily_metrics.csv) · [Ranked cards and representative transactions](results/forward_v1/final/review_queue.csv) · [Training windows, totals and win/tie/loss counts](results/forward_v1/final/summary.json)

![Cumulative additional fraud-positive card-days identified by R3 over R1 across both 14-day windows](results/forward_v1/evidence/final_cumulative_net_hits.png)

## Reproduce the experiments

Use Python 3.14 and the pinned dependencies. Run these commands in PowerShell from the repository root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

A fresh output directory keeps your run separate from the published evidence. The first command verifies each requested partition against its pinned SHA-256 and downloads missing files. The second command checks the frozen selection and its development results before replaying either final window.

```powershell
python -m fraudrisk.experiments development --output results/my_forward_run
python -m fraudrisk.experiments final --output results/my_forward_run
python -m unittest discover -v
```

### Train, score and settle one day

The CLI returns JSON. These three PowerShell commands pass the published model and run IDs to the next operation. The train command defaults to the strategy in the checked-in selection. Evaluation at July 23 midnight returns `pending`. By July 30 midnight every July 22 label has matured.

```powershell
$model = python -m fraudrisk train --as-of 2018-07-22 | ConvertFrom-Json
$run = python -m fraudrisk score-day --date 2018-07-22 --model $model.model_id | ConvertFrom-Json
python -m fraudrisk evaluate --run $run.run_id --as-of 2018-07-30
```

The store defaults to `results/batch`. Under `models/<model_id>/` the estimator is paired with its training dates, ordered features, input digest and software versions. Under `runs/<run_id>/` the queue records the model ID and representative transaction for each card. Outputs are validated in a temporary directory before publication. Scoring the same inputs again returns the existing validated run. [Batch implementation](fraudrisk/batch.py)

The two final-window model bundles and one published queue per bundle are available below. To create a fresh store on your machine, use the commands above. [Pending and settled evaluation receipts](results/batch_v1/examples.json)

| Training cutoff | Fitted model | Training metadata | First daily queue | Settled hits / reviews |
| --- | --- | --- | --- | ---: |
| 2018-07-22 | [R3 model](results/batch_v1/models/model-d3ab0224de63a23a1726a3c4d73e477953deaf4e9115c4cf96896b067d6a323d/model.joblib) | [Snapshot](results/batch_v1/models/model-d3ab0224de63a23a1726a3c4d73e477953deaf4e9115c4cf96896b067d6a323d/metadata.json) | [100 ranked cards](results/batch_v1/runs/run-a3f514b8e6e7ca962648851a0b9d6792e377bace5a0c55ab5bf4c1ca5710dcc5/review_queue.csv) | 10 / 100 |
| 2018-08-05 | [R3 model](results/batch_v1/models/model-72b4b549e5451e77693342306eeb73d8a58611705cf3c478fa7556871d984b32/model.joblib) | [Snapshot](results/batch_v1/models/model-72b4b549e5451e77693342306eeb73d8a58611705cf3c478fa7556871d984b32/metadata.json) | [100 ranked cards](results/batch_v1/runs/run-1c592301d6ac6a90aff570571389ce1c3b3b20f09500f5f8e08b9e91f5fc1aca/review_queue.csv) | 14 / 100 |

## Development results

Four strategies shared the same daily candidates and 100 review slots. Each learned model trained on the same 28 days of mature transactions at the start of each window. The selection criterion was mean daily hits across 42 days, with ties resolved in order R0, R1, R2, R3.

| Strategy | June 3–16 | June 17–30 | July 1–14 | Total hits / 4,200 reviews |
| --- | ---: | ---: | ---: | ---: |
| R0 · Transaction amount | 90 | 73 | 91 | 254 |
| R1 · Logistic regression with card spending history | 112 | 88 | 100 | 300 |
| R2 · R1 plus terminal history | 266 | 249 | 210 | 725 |
| R3 · Histogram gradient boosting, same inputs as R2 | 298 | 270 | 233 | **801** |

Adding terminal history to logistic regression contributed 425 additional fraud-positive card-days. Changing the estimator to gradient boosting contributed another 76. R3 led in each development window, so its features and hyperparameters were frozen for both forward windows. The seven days between development and final scoring allowed the last development labels to mature. [Daily development metrics](results/forward_v1/development/daily_metrics.csv) · [All paired differences](results/forward_v1/development/paired_deltas.csv) · [Frozen selection and configuration](results/forward_v1/selection.json)

## How time enters a score

| Step | Information available |
| --- | --- |
| Train at midnight `T` | Fit on transactions in `[T − 35 days, T − 7 days)`. A label arriving exactly at `T` is excluded. Refit every 14 days and freeze the model within each window. |
| Card spending on day `D` | Divide the current amount by the card's median over `[D − 7 days, D)`. Fall back to the pooled historical median, then to a ratio of 1 if no positive denominator exists. |
| Terminal history on day `D` | Count transactions in `[D − 14 days, D − 7 days)`. Compute the fraud rate as `(terminal frauds + 20 × global rate) / (terminal transactions + 20)`. A new terminal gets zero volume and the global rate. |
| Assign review slots at close | Exclude cards with confirmed fraud anywhere in the dataset before close. Rank transactions by score descending, then card ID and transaction ID ascending. Keep the first transaction per card and review up to 100 cards. |
| Evaluate a published queue | Precision divides hits by reviewed cards. Coverage divides hits by eligible fraud-positive cards. A zero denominator gives an undefined rate. |

Date boundaries use the simulated dataset's clock. The simulator includes high-amount and compromised-terminal patterns. The estimates describe this replay at a fixed review budget. [Shared model and feature code](fraudrisk/core.py) · [Daily partitions at the pinned upstream revision](https://github.com/Fraud-Detection-Handbook/simulated-data-raw/tree/6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a/data) · [Fraud Detection Handbook evaluation methodology](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_4_PerformanceMetrics/TopKBased.html)

## Trace a change in the review queue

On June 4, the first development day when each model caught a card the other missed, the raw records contain 9,575 transactions. Of 3,748 active cards, 1,346 already had confirmed fraud at close. That left 2,402 candidates, including 34 fraud-positive cards. With 100 reviews each, R1 hit 10 and R3 hit 20. R3 gained 12 hits and gave up two.

| Simulated card | R1 rank | R3 rank | What changed |
| --- | ---: | ---: | --- |
| 148 | 2,011 | 17 | R1 picked transaction 621419 ($27.25) to represent the card. R3 picked 619482 ($25.37) at terminal 7868. All five transactions in that terminal's mature history were fraudulent, yielding a smoothed rate of 20.70%. Transaction 619482 was later confirmed fraudulent. |
| 1151 | 88 | 367 | Both models picked transaction 614673 ($154.41), which proved legitimate. Another transaction on the card, 617178, proved fraudulent. R1 earned a card-day hit by putting the card inside its first 100. |

The independent audit recomputes eligibility and outcomes directly from raw transactions. Case records include both representative transactions, ranks outside the top 100, the spending ratio, terminal counts and the eventual card-day outcome. [Audit counts](results/forward_v1/evidence/development_audit.json) · [Case records](results/forward_v1/evidence/development_cases.csv) · [Hit counts and denominators by presence of card or terminal history](results/forward_v1/evidence/development_subgroups.csv)

```powershell
python -m fraudrisk.evidence development --run results/my_forward_run
python -m fraudrisk.evidence final --run results/my_forward_run
```

## Local batch performance

The same frozen July 22 R3 bundle scored **66,812 transactions** across July 22–28 in each of three rounds on an AMD Ryzen 7 H 260, Windows 11, Python 3.14.6. Every round started with a fresh output store and a verified local data cache. Seven daily jobs each reread history from April 1 to the scoring day, totaling 7,784,951 historical and current input rows read per round.

| Round | Seven daily jobs, seconds | Slowest day, seconds | Scoring-day transactions/second |
| --- | ---: | ---: | ---: |
| 1 | 47.68 | 7.34 | 1,401 |
| 2 | 49.53 | 7.28 | 1,349 |
| 3 | 49.44 | 7.21 | 1,351 |

Median time was **7.01 seconds per daily job** and **49.44 seconds per week**. The median weekly phase times were 47.46 s for verified partition loading, 0.68 s for feature work including eligibility, 0.63 s for prediction, 0.06 s for ranking and 0.28 s for output validation and publication. Total in-process wall time includes model and manifest checks. Training, interpreter startup and post-run comparisons are outside the timed interval. The OS file cache was retained between runs. The benchmark requested one thread. MKL and one OpenMP runtime reported one, and a second OpenMP runtime reported 16. [All 21 daily timings](results/benchmark_v1/daily_timings.csv) · [Per-round timings](results/benchmark_v1/round_timings.csv) · [Hardware, runtime and timer definitions](results/benchmark_v1/summary.json)

Each of the seven dates matched the experimental replay on rank, card and representative transaction. All three fresh publications of each date produced identical queue bytes. An injected failure immediately before publication left no partial run. The retry produced the original queue, and a subsequent call reused it. July 22 was still pending on July 29 at midnight and settled on July 30 with 10 hits among 17 eligible fraud-positive cards. [Published example queue](results/benchmark_v1/demo_review_queue.csv)

```powershell
python -m fraudrisk.benchmark --train-as-of 2018-07-22 --score-start 2018-07-22 --score-end 2018-07-29 --replay-queue results/forward_v1/final/review_queue.csv --replay-metrics results/forward_v1/final/daily_metrics.csv --threads 1 --output results/my_benchmark
```

## Résumé evidence

- Built a card-level fraud ranking pipeline with seven-day label delays. Across 267,908 simulated transactions and 100 reviews per day, gradient boosting identified 368 fraud-positive card-days versus 144 for logistic regression over 28 forward-test days. [Evaluation evidence](results/forward_v1/final/summary.json)
- Built versioned training and batch scoring with atomic queue publication and delayed-label settlement. Processed 66,812 simulated transactions in a median 49.44 s on a Ryzen 7 H 260, including historical data I/O, and reproduced all seven daily queues across three runs. [Benchmark evidence](results/benchmark_v1/summary.json)
