"""Measure three complete daily scoring rounds and verify batch publication."""

import argparse
import hashlib
import json
import os
import platform
from datetime import date, timedelta
from pathlib import Path
from shutil import copytree
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from fraudrisk import batch
from baseline import TRAIN_START
from handbook_data import REVISION


KEY_COLUMNS = ["rank", "CUSTOMER_ID", "TRANSACTION_ID"]
PHASES = ("load", "feature", "prediction", "ranking", "publish", "total")
OUTCOME_COLUMNS = (
    "fraud_cards_hit", "eligible_fraud_cards", "card_precision_at_100", "fraud_card_coverage"
)


def processor_name():
    if os.name == "nt":
        import winreg

        try:
            registry_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, registry_path) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def report_hardware(threads):
    return {
        "cpu": processor_name(),
        "logical_processors": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "thread_limit": threads,
        "threadpools": [
            {key: pool[key] for key in ("internal_api", "num_threads", "version")}
            for pool in threadpool_info()
        ],
    }


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_replay(queue_path, replay, day):
    observed = pd.read_csv(queue_path, usecols=KEY_COLUMNS)[KEY_COLUMNS]
    expected = replay.loc[replay.date.eq(day), KEY_COLUMNS].reset_index(drop=True)
    if expected.empty:
        raise ValueError(f"Replay queue lacks rows for {day}")
    pd.testing.assert_frame_equal(observed, expected, check_exact=True)


def verify_publication(day, model_id, store, cache, published_queue):
    def fail_before_publish(staging, target):
        if not staging.is_dir() or target.exists():
            raise AssertionError(f"Unexpected publication state for {target}")
        raise OSError("benchmark interrupted publication")

    runs_path = store / "runs"
    with patch.object(batch, "_commit", side_effect=fail_before_publish):
        try:
            batch.score_command(day, model_id, store=store, cache=cache)
        except OSError as error:
            if str(error) != "benchmark interrupted publication":
                raise
        else:
            raise AssertionError("Injected publication failure was not raised")
    if runs_path.exists() and any(runs_path.iterdir()):
        raise AssertionError("A run appeared after interrupted publication")
    retried = batch.score_command(day, model_id, store=store, cache=cache)
    run_id = retried["run_id"]
    retry_queue = runs_path / run_id / "review_queue.csv"
    if retry_queue.read_bytes() != published_queue:
        raise AssertionError("Recovered queue bytes differ from measured queue")
    duplicate = batch.score_command(day, model_id, store=store, cache=cache)
    if not duplicate["reused"] or duplicate["run_id"] != run_id:
        raise AssertionError("Scoring retry did not resolve to the original run")

    pending_at = (date.fromisoformat(day) + timedelta(days=7)).isoformat()
    settled_at = (date.fromisoformat(day) + timedelta(days=8)).isoformat()
    pending = batch.evaluate_command(run_id, pending_at, store=store, cache=cache)
    settled = batch.evaluate_command(run_id, settled_at, store=store, cache=cache)
    if pending["status"] != "pending" or any(pending[key] is not None for key in OUTCOME_COLUMNS):
        raise AssertionError("Evaluation exposed results before the day's labels matured")
    if settled["status"] != "settled" or settled["fraud_cards_hit"] is None:
        raise AssertionError("Evaluation did not settle after the day's labels matured")
    if retry_queue.read_bytes() != published_queue:
        raise AssertionError("Retry or evaluation altered the published queue")
    return {
        "run_id": run_id,
        "interrupted_publication_left_no_run": True,
        "recovered_queue_byte_identical": True,
        "idempotent_rescore_reused_run": True,
        "pending_evaluation": pending,
        "settled_evaluation": settled,
    }


def benchmark(args, days):
    replay = pd.read_csv(args.replay_queue, dtype={"date": str})
    metrics = pd.read_csv(args.replay_metrics, dtype={"date": str}, float_precision="round_trip")
    rows = []
    queue_bytes = {}
    with TemporaryDirectory(prefix="fraud-benchmark-", dir=args.output) as directory:
        workspace = Path(directory)
        source = workspace / "model-source"
        trained = batch.train_command(
            args.train_as_of, strategy=args.strategy, selection=args.selection, store=source, cache=args.cache,
        )
        model_id = trained["model_id"]
        strategy = trained["inputs"]["strategy"]
        replay = replay.loc[replay.strategy.eq(strategy)]
        metrics = metrics.loc[metrics.strategy.eq(strategy)].set_index("date")
        for round_number in range(1, 4):
            store = workspace / f"round-{round_number}"
            copytree(source / "models", store / "models")
            for day in days:
                result = batch.score_command(day, model_id, store=store, cache=args.cache)
                if result["reused"]:
                    raise AssertionError("Timing round encountered a previously published run")
                run_id = result["run_id"]
                queue_path = store / "runs" / run_id / "review_queue.csv"
                assert_replay(queue_path, replay, day)
                for key in ("eligible_cards", "reviewed_cards"):
                    if result[key] != metrics.at[day, key]:
                        raise AssertionError(f"{key} differs from replay for {day}")
                identity = (run_id, queue_path.read_bytes())
                if identity != queue_bytes.setdefault(day, identity):
                    raise AssertionError(f"Scoring rerun changed identity or queue bytes for {day}")
                rows.append({
                    "round": round_number,
                    "date": day,
                    "run_id": run_id,
                    **{key: result[key] for key in (
                        "day_transactions", "loaded_transactions", "eligible_cards", "reviewed_cards"
                    )},
                    **{f"{phase}_seconds": result["timings_seconds"][phase] for phase in PHASES},
                })
        retry_store = workspace / "publication-retry"
        copytree(source / "models", retry_store / "models")
        acceptance = verify_publication(days[0], model_id, retry_store, args.cache, queue_bytes[days[0]][1])
        for key in OUTCOME_COLUMNS:
            measured = acceptance["settled_evaluation"][key]
            reference = metrics.at[days[0], key]
            equal = pd.isna(reference) if measured is None else measured == reference
            if not equal:
                raise AssertionError(f"Settled {key} differs from replay for {days[0]}")
        acceptance["settled_metrics_match_replay"] = True
        model_metadata = json.loads((source / "models" / model_id / "metadata.json").read_text())
    return pd.DataFrame(rows), trained, model_metadata, acceptance, queue_bytes[days[0]][1]


def run(args):
    days = pd.date_range(args.score_start, args.score_end, inclusive="left").strftime("%Y-%m-%d").tolist()
    if not days:
        raise ValueError("Expected a nonempty scoring date range")
    for day in pd.date_range(TRAIN_START, days[-1]):
        partition = args.cache / f"{day:%Y-%m-%d}.pkl"
        if not partition.is_file():
            raise ValueError(f"Populate the local cache before measuring: {partition}")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        hardware = report_hardware(args.threads)
        daily, trained, model_metadata, acceptance, demo_queue = benchmark(args, days)
    phase_columns = [f"{phase}_seconds" for phase in PHASES]
    aggregate = daily.groupby("round")[["day_transactions", "loaded_transactions", *phase_columns]].sum()
    aggregate["score_day_transactions_per_second"] = aggregate.day_transactions / aggregate.total_seconds
    aggregate["worst_day_seconds"] = daily.groupby("round").total_seconds.max()
    model_choice = ["--strategy", args.strategy] if args.strategy else ["--selection", str(args.selection)]
    summary = {
        "revision": REVISION,
        "hardware_and_runtime": hardware,
        "model_id": trained["model_id"],
        "strategy": model_metadata["inputs"]["strategy"],
        "model_metadata": model_metadata,
        "train_as_of": args.train_as_of,
        "score_start": args.score_start,
        "score_end_exclusive": args.score_end,
        "cache": str(args.cache),
        "replay_queue": str(args.replay_queue),
        "replay_queue_sha256": hash_file(args.replay_queue),
        "replay_metrics": str(args.replay_metrics),
        "replay_metrics_sha256": hash_file(args.replay_metrics),
        "reproduce": [
            "python", "-m", "fraudrisk.benchmark", *model_choice,
            "--train-as-of", args.train_as_of, "--score-start", args.score_start,
            "--score-end", args.score_end, "--cache", str(args.cache),
            "--replay-queue", str(args.replay_queue), "--replay-metrics", str(args.replay_metrics),
            "--threads", str(args.threads),
            "--output", str(args.output),
        ],
        "measurement_scope": (
            "Three full rounds on fresh run stores with the identical trained model bundle. "
            "In-process wall time includes historical partition I/O from the verified local cache, "
            "feature computation, prediction, ranking, output validation and publication. "
            "Training, model copy, process imports, replay comparison and the untimed fault/retry "
            "exercise are outside the measured interval. The OS file cache was not flushed. "
            "Model and manifest reads before partition loading are included in total. "
            "Throughput uses scoring-day transactions divided by total elapsed scoring time."
        ),
        "matched_replay_dates": days,
        "all_rounds_published_identical_queue_bytes": True,
        "median_round_seconds": median(aggregate.total_seconds),
        "worst_round_seconds": float(aggregate.total_seconds.max()),
        "median_day_seconds": median(daily.total_seconds),
        "worst_day_seconds": float(daily.total_seconds.max()),
        "median_round_transactions_per_second": median(aggregate.score_day_transactions_per_second),
        "lowest_round_transactions_per_second": float(aggregate.score_day_transactions_per_second.min()),
        "median_round_phase_seconds": {
            phase: median(aggregate[f"{phase}_seconds"]) for phase in PHASES if phase != "total"
        },
        "publication_and_evaluation_check": acceptance,
    }
    daily.to_csv(args.output / "daily_timings.csv", index=False)
    aggregate.to_csv(args.output / "round_timings.csv")
    (args.output / "demo_review_queue.csv").write_bytes(demo_queue)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    model_choice = parser.add_mutually_exclusive_group()
    model_choice.add_argument("--strategy", choices=("R0", "R1", "R2", "R3"))
    model_choice.add_argument("--selection", type=Path, default=Path("results/forward_v1/selection.json"))
    parser.add_argument("--train-as-of", required=True)
    parser.add_argument("--score-start", required=True)
    parser.add_argument("--score-end", required=True, help="exclusive")
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    parser.add_argument("--replay-queue", required=True, type=Path)
    parser.add_argument("--replay-metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.threads < 1:
        parser.error("--threads must be at least 1")
    run(arguments)
