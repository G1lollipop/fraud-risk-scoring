"""Run the preregistered chronological development and forward replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import sklearn

from baseline import logistic_model
from handbook_data import REVISION, ROOT
from fraudrisk import core

DEVELOPMENT_WINDOWS = (
    ("development_a", "2018-06-03", "2018-06-17"),
    ("development_b", "2018-06-17", "2018-07-01"),
    ("development_c", "2018-07-01", "2018-07-15"),
)
FINAL_WINDOWS = (
    ("final_a", "2018-07-22", "2018-08-05"),
    ("final_b", "2018-08-05", "2018-08-19"),
)
SELECTION_AS_OF = "2018-07-22"
REFERENCE = "R0"
COMPARISON = "R1"
ARTIFACTS = ("daily_metrics.csv", "review_queue.csv", "paired_deltas.csv", "summary.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def manifest_hashes(end_exclusive):
    days = pd.date_range(core.TRAIN_START, end_exclusive, inclusive="left")
    needed = {day.date().isoformat() for day in days}
    covered = set()
    hashes = {}
    paths = core.SOURCE_MANIFESTS
    if pd.Timestamp(end_exclusive) <= pd.Timestamp(DEVELOPMENT_WINDOWS[-1][2]):
        paths = paths[:-1]
    for path in paths:
        dates = needed.intersection(json.loads(path.read_text(encoding="utf-8")))
        if dates:
            hashes[path.name] = sha256(path)
            covered.update(dates)
    if missing := sorted(needed - covered):
        raise ValueError(f"Missing checksum dates {missing[0]} to {missing[-1]}")
    return hashes


def configuration():
    return {
        "upstream_revision": REVISION,
        "development_manifests_sha256": manifest_hashes(DEVELOPMENT_WINDOWS[-1][2]),
        "source_sha256": {
            str(path.relative_to(ROOT).as_posix()): sha256(path)
            for path in (
                Path(__file__).resolve(), Path(core.__file__).resolve(),
                ROOT / "handbook_data.py", ROOT / "baseline.py", ROOT / "compare_history.py",
            )
        },
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "development_windows": [list(window) for window in DEVELOPMENT_WINDOWS],
        "final_windows": [list(window) for window in FINAL_WINDOWS],
        "selection_as_of": SELECTION_AS_OF,
        "selection_rule": "Highest mean daily hits over development; ties go to the simplest strategy.",
        "simplest_first": list(core.STRATEGIES),
        "comparison_strategy": COMPARISON,
        "reference_strategy": REFERENCE,
        "daily_review_budget": core.BUDGET,
        "label_delay_days": core.DELAY.days,
        "training_lookback_days": core.TRAIN_LOOKBACK.days,
        "training_label_rule": "Label availability must be strictly before training cutoff.",
        "eligibility_rule": "Exclude cards with fraud labels available strictly before scoring-day close.",
        "card_history_days": 7,
        "terminal_history_day_offsets": [-14, -7],
        "terminal_prior_weight": core.TERMINAL_PRIOR_WEIGHT,
        "feature_order": {strategy: list(names) for strategy, names in core.FEATURE_COLUMNS.items()},
        "logistic_regression": logistic_model().steps[-1][1].get_params(),
        "hist_gradient_boosting": core.TREE_PARAMS,
    }


def pairs_for(phase, strategies):
    if phase == "development":
        return [(strategy, reference) for i, strategy in enumerate(strategies) for reference in strategies[:i]]
    winner = strategies[0]
    return list(dict.fromkeys([(winner, COMPARISON), (winner, REFERENCE), (COMPARISON, REFERENCE)]))


def replay(data, windows, strategies):
    daily_rows, queues, training = [], [], {}
    for window, first, end in windows:
        cutoff = pd.Timestamp(first)
        train_days = pd.date_range(
            cutoff - core.TRAIN_LOOKBACK, cutoff - core.DELAY, inclusive="left"
        )
        score_days = pd.date_range(cutoff, end, inclusive="left")
        featured = core.build_features(
            data, train_days.union(score_days), terminal=any(s in ("R2", "R3") for s in strategies)
        )
        models = {}
        train_counts = set()
        for strategy in strategies:
            if strategy == REFERENCE:
                models[strategy] = None
                continue
            model, rows, frauds = core.train_model(data, cutoff, strategy, featured=featured)
            models[strategy] = model
            train_counts.add((int(rows), int(frauds)))
        if len(train_counts) != 1:
            raise ValueError(f"Expected training models to share training rows for {window}")
        rows, frauds = train_counts.pop()
        training[window] = {
            "cutoff": first,
            "train_start": train_days[0].date().isoformat(),
            "train_end_exclusive": (cutoff - core.DELAY).date().isoformat(),
            "train_transactions": rows,
            "train_fraud_transactions": frauds,
            "score_start": first,
            "score_end_exclusive": end,
            "score_transactions_before_filter": int(
                ((data.TX_DATETIME >= cutoff) & (data.TX_DATETIME < pd.Timestamp(end))).sum()
            ),
        }
        for day in score_days:
            candidates = core.eligible_day(data, day)
            expected = candidates.CUSTOMER_ID.nunique()
            day_queues = {}
            for strategy in strategies:
                queue, count = core.score_day(
                    data, day, strategy, models[strategy], featured=featured, candidates=candidates
                )
                if count != expected or len(queue) != min(expected, core.BUDGET):
                    raise ValueError(f"Inconsistent candidate count or queue size for {day} {strategy}")
                day_queues[strategy] = queue
            for strategy, queue in day_queues.items():
                daily_rows.append({
                    "date": day, "window": window, "strategy": strategy,
                    **core.day_metrics(queue, candidates),
                })
                queues.append(queue.assign(window=window, strategy=strategy))
    queue_columns = ["date", "window", "strategy", "rank", "CUSTOMER_ID", "TRANSACTION_ID", "risk_score"]
    return pd.DataFrame(daily_rows), pd.concat(queues, ignore_index=True)[queue_columns], training


def metrics_by_strategy(daily):
    totals = {}
    for strategy, rows in daily.groupby("strategy", sort=False):
        hits = int(rows.fraud_cards_hit.sum())
        reviewed = int(rows.reviewed_cards.sum())
        eligible_fraud = int(rows.eligible_fraud_cards.sum())
        totals[strategy] = {
            "days": len(rows),
            "eligible_card_days": int(rows.eligible_cards.sum()),
            "reviewed_card_days": reviewed,
            "eligible_fraud_card_days": eligible_fraud,
            "fraud_card_days_hit": hits,
            "mean_daily_fraud_cards_hit": hits / len(rows),
            "card_precision_at_100": hits / reviewed if reviewed else None,
            "fraud_card_coverage": hits / eligible_fraud if eligible_fraud else None,
        }
    return totals


def compare(daily, pairs):
    hits = daily.pivot(index=["date", "window"], columns="strategy", values="fraud_cards_hit")
    return pd.concat([
        (hits[strategy] - hits[reference]).rename("delta_fraud_card_days").reset_index()
        .assign(strategy=strategy, reference=reference)
        for strategy, reference in pairs
    ], ignore_index=True)


def comparison_totals(deltas):
    return [
        {
            "strategy": strategy,
            "reference": reference,
            "net_fraud_card_days": int(rows.delta_fraud_card_days.sum()),
            "mean_daily_delta": float(rows.delta_fraud_card_days.mean()),
            "win_days": int(rows.delta_fraud_card_days.gt(0).sum()),
            "tie_days": int(rows.delta_fraud_card_days.eq(0).sum()),
            "loss_days": int(rows.delta_fraud_card_days.lt(0).sum()),
        }
        for (strategy, reference), rows in deltas.groupby(["strategy", "reference"], sort=False)
    ]


def select_strategy(totals):
    return max(core.STRATEGIES, key=lambda strategy: totals[strategy]["mean_daily_fraud_cards_hit"])


def selection_payload(output, config, totals):
    return {
        "selected_strategy": select_strategy(totals),
        "comparison_strategy": COMPARISON,
        "reference_strategy": REFERENCE,
        "selection_as_of": SELECTION_AS_OF,
        "selection_reason": config["selection_rule"],
        "development_mean_daily_fraud_cards_hit": {
            strategy: totals[strategy]["mean_daily_fraud_cards_hit"] for strategy in core.STRATEGIES
        },
        "configuration": config,
        "development_artifacts_sha256": {
            name: sha256(output / "development" / name) for name in ARTIFACTS
        },
    }


def frozen_selection(output, config):
    path = output / "selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    summary = json.loads((output / "development/summary.json").read_text(encoding="utf-8"))
    if selection != selection_payload(output, config, summary["combined"]["strategies"]):
        raise ValueError("Frozen selection disagrees with development evidence or configuration")
    return selection["selected_strategy"], sha256(path)


def run(phase, cache, output):
    config = configuration()
    selection_path = output / "selection.json"
    selection_sha = None
    if phase == "development":
        if selection_path.exists() or (output / "final").exists():
            raise FileExistsError("This output already has a frozen selection. Choose a fresh output.")
        windows, strategies = DEVELOPMENT_WINDOWS, list(core.STRATEGIES)
    else:
        selected, selection_sha = frozen_selection(output, config)
        windows, strategies = FINAL_WINDOWS, list(dict.fromkeys([selected, COMPARISON, REFERENCE]))

    destination = output / phase
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    manifests = manifest_hashes(windows[-1][2])
    data = core.load_data(cache, pd.Timestamp(windows[-1][2]))
    daily, queue, training = replay(data, windows, strategies)
    deltas = compare(daily, pairs_for(phase, strategies))
    combined = metrics_by_strategy(daily)
    summary = {
        "phase": phase,
        "configuration": config,
        "data_manifest_sha256": manifests,
        "loaded_transactions": len(data),
        "selection_sha256": selection_sha,
        "windows": {
            name: {
                **training[name],
                "strategies": metrics_by_strategy(daily.loc[daily.window.eq(name)]),
                "comparisons": comparison_totals(deltas.loc[deltas.window.eq(name)]),
            }
            for name, _, _ in windows
        },
        "combined": {
            "score_transactions_before_filter": sum(w["score_transactions_before_filter"] for w in training.values()),
            "strategies": combined,
            "comparisons": comparison_totals(deltas),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        staging = Path(scratch) / phase
        staging.mkdir()
        daily.to_csv(staging / "daily_metrics.csv", index=False)
        queue.to_csv(staging / "review_queue.csv", index=False)
        deltas.to_csv(staging / "paired_deltas.csv", index=False)
        write_json(staging / "summary.json", summary)
        if phase == "development":
            write_json(Path(scratch) / "selection.json", selection_payload(Path(scratch), config, combined))
        staging.rename(destination)
        if phase == "development":
            os.replace(Path(scratch) / "selection.json", selection_path)
    print(json.dumps(summary["combined"], indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "final"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/forward_v1")
    args = parser.parse_args()
    run(args.phase, args.cache, args.output)


if __name__ == "__main__":
    main()
