"""Versioned daily batch scoring and settlement."""

import hashlib
import io
import json
import os
import re
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from handbook_data import REVISION, ROOT
from . import core
from . import experiments

DEFAULT_CACHE = ROOT / "data" / "raw"
DEFAULT_STORE = ROOT / "results" / "batch"
DEFAULT_SELECTION = ROOT / "results" / "forward_v1" / "selection.json"
SCHEMA_VERSION = 1
QUEUE_COLUMNS = ["date", "rank", "CUSTOMER_ID", "TRANSACTION_ID", "risk_score", "model_id"]
OUTCOME_FIELDS = [
    "fraud_cards_hit", "eligible_fraud_cards", "card_precision_at_100", "fraud_card_coverage"
]


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _read_json(path):
    return json.loads(path.read_bytes())


def _date(day):
    return day.date().isoformat()


def _identity(kind, inputs):
    return f"{kind}-{_sha256(_json_bytes(inputs))}"


def _artifact_path(store, collection, kind, artifact_id):
    if not re.fullmatch(f"{kind}-[0-9a-f]{{64}}", artifact_id):
        raise ValueError(f"Invalid {kind} ID: {artifact_id}")
    return store / collection / artifact_id


def _versions():
    return {
        "python": python_version(),
        **{name: version(name) for name in ("joblib", "numpy", "pandas", "scikit-learn")},
    }


def _implementation_digest():
    files = [Path(__file__), Path(core.__file__), ROOT / "baseline.py",
             ROOT / "compare_history.py", ROOT / "handbook_data.py"]
    return _sha256(_json_bytes({path.name: experiments.sha256(path) for path in files}))


def _input_snapshot(end):
    dates = {_date(day) for day in pd.date_range(core.TRAIN_START, end, inclusive="left")}
    checksums = {}
    for path in core.SOURCE_MANIFESTS:
        if not path.is_file():
            continue
        for date, digest in _read_json(path).items():
            if date in dates:
                if date in checksums and checksums[date] != digest:
                    raise ValueError(f"Conflicting source checksums for {date}")
                checksums[date] = digest
    if missing := sorted(dates - checksums.keys()):
        raise ValueError(f"Missing source checksums for {missing[0]} through {missing[-1]}")
    return {
        "revision": REVISION,
        "partitions": len(dates),
        "start": _date(core.TRAIN_START),
        "end_exclusive": _date(end),
        "sha256": _sha256(_json_bytes(checksums)),
    }


def _commit(staging, target):
    # Both directories live on the same filesystem. A published target is nonempty.
    os.rename(staging, target)


def _publish(target, write, validate):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=target.parent) as temp:
        staging = Path(temp)
        write(staging)
        validate(staging)
        try:
            _commit(staging, target)
        except OSError:
            if not target.is_dir():
                raise
            validate(target)
            return True
    return False


def _read_artifact(path, kind, artifact_id):
    metadata = _read_json(path / "metadata.json")
    inputs = metadata["inputs"]
    if (metadata[f"{kind}_id"] != artifact_id
            or _identity(kind, inputs) != artifact_id
            or inputs["schema_version"] != SCHEMA_VERSION):
        raise ValueError(f"Invalid {kind} metadata in {path}")
    return metadata


def _read_model(path, model_id):
    metadata = _read_artifact(path, "model", model_id)
    inputs = metadata["inputs"]
    strategy = inputs["strategy"]
    if (strategy not in core.FEATURE_COLUMNS
            or inputs["feature_order"] != list(core.FEATURE_COLUMNS[strategy])
            or inputs["library_versions"] != _versions()
            or inputs["implementation_sha256"] != _implementation_digest()):
        raise ValueError(f"Incompatible model version or feature order in {path}")
    payload = (path / "model.joblib").read_bytes()
    if _sha256(payload) != metadata["model_sha256"]:
        raise ValueError(f"Model checksum mismatch in {path}")
    # Models are serialized by train in the same trusted local store.
    model = joblib.load(io.BytesIO(payload))
    if strategy == "R0":
        if model is not None:
            raise ValueError("R0 must contain the amount-sorting model marker")
    elif (not callable(getattr(model, "predict_proba", None))
          or list(getattr(model, "feature_names_in_", [])) != inputs["feature_order"]
          or list(getattr(model, "classes_", [])) != [0, 1]):
        raise ValueError(f"Model payload does not match its feature order or classes in {path}")
    return metadata, model


def train_command(as_of, *, strategy=None, store=DEFAULT_STORE, cache=DEFAULT_CACHE,
                  selection=DEFAULT_SELECTION):
    as_of = core.calendar_day(as_of)
    selection_digest = None
    if strategy is None:
        if as_of < core.calendar_day(experiments.SELECTION_AS_OF):
            raise ValueError(f"Frozen selection is available from {experiments.SELECTION_AS_OF}")
        selection = Path(selection)
        if selection.name != "selection.json":
            raise ValueError("Expected the experiment's selection.json path")
        strategy, selection_digest = experiments.frozen_selection(
            selection.parent, experiments.configuration()
        )
    if strategy not in core.FEATURE_COLUMNS:
        raise ValueError(f"Unknown strategy: {strategy}")
    train_start = as_of - core.TRAIN_LOOKBACK
    if train_start < core.TRAIN_START:
        raise ValueError(f"Training window begins before {_date(core.TRAIN_START)}")
    train_end = as_of - core.DELAY
    inputs = {
        "schema_version": SCHEMA_VERSION,
        "strategy": strategy,
        "feature_order": list(core.FEATURE_COLUMNS[strategy]),
        "as_of": _date(as_of),
        "train_start": _date(train_start),
        "train_end_exclusive": _date(train_end),
        "selection_sha256": selection_digest,
        "data": _input_snapshot(train_end),
        "library_versions": _versions(),
        "implementation_sha256": _implementation_digest(),
    }
    model_id = _identity("model", inputs)
    target = _artifact_path(Path(store), "models", "model", model_id)
    if target.is_dir():
        metadata, _ = _read_model(target, model_id)
        return {**metadata, "reused": True}

    data = core.load_data(Path(cache), train_end)
    model, train_rows, train_frauds = core.train_model(data, as_of, strategy)

    def write(staging):
        model_file = staging / "model.joblib"
        joblib.dump(model, model_file)
        metadata = {
            "model_id": model_id,
            "inputs": inputs,
            "train_transactions": train_rows,
            "train_fraud_transactions": train_frauds,
            "model_sha256": _sha256(model_file.read_bytes()),
        }
        (staging / "metadata.json").write_bytes(_json_bytes(metadata))

    reused = _publish(target, write, lambda path: _read_model(path, model_id))
    return {**_read_json(target / "metadata.json"), "reused": reused}


def _read_run(path, run_id):
    metadata = _read_artifact(path, "run", run_id)
    inputs = metadata["inputs"]
    payload = (path / "review_queue.csv").read_bytes()
    if _sha256(payload) != metadata["queue_sha256"]:
        raise ValueError(f"Queue checksum mismatch in {path}")
    queue = pd.read_csv(io.BytesIO(payload), float_precision="round_trip",
                        dtype={"date": str, "model_id": str})
    if list(queue.columns) != QUEUE_COLUMNS:
        raise ValueError(f"Unexpected queue columns in {path}")
    eligible = metadata["eligible_cards"]
    reviewed = metadata["reviewed_cards"]
    integers = ("rank", "CUSTOMER_ID", "TRANSACTION_ID")
    if (metadata["date"] != inputs["date"]
            or inputs["budget"] != core.BUDGET
            or type(eligible) is not int or eligible < 0 or type(reviewed) is not int
            or len(queue) != min(inputs["budget"], eligible) or len(queue) != reviewed
            or queue.isna().any().any()
            or queue.CUSTOMER_ID.duplicated().any() or queue.TRANSACTION_ID.duplicated().any()
            or queue["rank"].tolist() != list(range(1, len(queue) + 1))
            or not queue.date.eq(inputs["date"]).all()
            or not queue.model_id.eq(inputs["model_id"]).all()
            or (len(queue) and (
                not all(pd.api.types.is_integer_dtype(queue[field]) for field in integers)
                or not pd.api.types.is_numeric_dtype(queue.risk_score)
                or not np.isfinite(queue.risk_score).all()
            ))):
        raise ValueError(f"Invalid review queue in {path}")
    ordered = queue.sort_values(
        ["risk_score", "CUSTOMER_ID", "TRANSACTION_ID"], ascending=[False, True, True]
    )
    if not ordered.index.equals(queue.index):
        raise ValueError(f"Incorrect ranking order in {path}")
    return metadata, queue


def _validate_candidates(queue, count, candidates):
    candidate_pairs = pd.MultiIndex.from_frame(candidates[["CUSTOMER_ID", "TRANSACTION_ID"]])
    reviewed_pairs = pd.MultiIndex.from_frame(queue[["CUSTOMER_ID", "TRANSACTION_ID"]])
    if count != candidates.CUSTOMER_ID.nunique() or not reviewed_pairs.isin(candidate_pairs).all():
        raise ValueError("Queue does not match the day's eligible transactions")


def score_command(date, model_id, *, store=DEFAULT_STORE, cache=DEFAULT_CACHE):
    start = perf_counter()
    day = core.calendar_day(date)
    store = Path(store)
    model_dir = _artifact_path(store, "models", "model", model_id)
    model_meta, model = _read_model(model_dir, model_id)
    model_inputs = model_meta["inputs"]
    if day < core.calendar_day(model_inputs["as_of"]):
        raise ValueError("Score date precedes the model's training cutoff")
    train_end = core.calendar_day(model_inputs["train_end_exclusive"])
    if _input_snapshot(train_end) != model_inputs["data"]:
        raise ValueError("Scoring source differs from the model's training snapshot")
    end = day + core.DAY
    snapshot = _input_snapshot(end)
    inputs = {
        "schema_version": SCHEMA_VERSION,
        "date": _date(day),
        "model_id": model_id,
        "model_sha256": model_meta["model_sha256"],
        "data": snapshot,
        "budget": core.BUDGET,
    }
    run_id = _identity("run", inputs)
    target = _artifact_path(store, "runs", "run", run_id)
    if target.is_dir():
        metadata, _ = _read_run(target, run_id)
        return {**metadata, "reused": True, "timings_seconds": {"total": perf_counter() - start}}

    began_load = perf_counter()
    data = core.load_data(Path(cache), end)
    began_feature = perf_counter()
    strategy = model_inputs["strategy"]
    candidates = core.eligible_day(data, day)
    featured = None
    if strategy != "R0":
        featured = core.build_features(data, [day], terminal=strategy in ("R2", "R3"))
    internal = {}
    queue, count = core.score_day(
        data, day, strategy, model, featured=featured, candidates=candidates, timings=internal
    )
    began_publish = perf_counter()
    timings = {
        "load": began_feature - began_load,
        "feature": began_publish - began_feature
        - internal["prediction_seconds"] - internal["ranking_seconds"],
        "prediction": internal["prediction_seconds"],
        "ranking": internal["ranking_seconds"],
    }
    queue = queue.assign(date=_date(day), model_id=model_id)
    day_transactions = int(data.TX_DATETIME.ge(day).sum())
    payload = queue.to_csv(index=False, lineterminator="\n").encode("utf-8")
    queue_digest = _sha256(payload)

    def write(staging):
        (staging / "review_queue.csv").write_bytes(payload)
        metadata = {
            "run_id": run_id,
            "date": _date(day),
            "inputs": inputs,
            "day_transactions": day_transactions,
            "loaded_transactions": len(data),
            "eligible_cards": count,
            "reviewed_cards": len(queue),
            "queue_sha256": queue_digest,
        }
        (staging / "metadata.json").write_bytes(_json_bytes(metadata))

    def validate(path):
        metadata, published = _read_run(path, run_id)
        _validate_candidates(published, metadata["eligible_cards"], candidates)
        if metadata["queue_sha256"] != queue_digest:
            raise ValueError("Published queue differs from the scored queue")

    reused = _publish(target, write, validate)
    metadata = _read_json(target / "metadata.json")
    timings["publish"] = perf_counter() - began_publish
    timings["total"] = perf_counter() - start
    return {**metadata, "reused": reused, "timings_seconds": timings}


def evaluate_command(run_id, as_of, *, store=DEFAULT_STORE, cache=DEFAULT_CACHE):
    as_of = core.calendar_day(as_of)
    target = _artifact_path(Path(store), "runs", "run", run_id)
    metadata, queue = _read_run(target, run_id)
    day = core.calendar_day(metadata["inputs"]["date"])
    if as_of < day:
        raise ValueError("Evaluation date precedes the score date")
    mature_on = day + core.DAY + core.DELAY
    result = {
        "run_id": run_id,
        "date": _date(day),
        "as_of": _date(as_of),
        "mature_on": _date(mature_on),
        "eligible_cards": metadata["eligible_cards"],
        "reviewed_cards": metadata["reviewed_cards"],
    }
    if as_of < mature_on:
        return {**result, "status": "pending", **dict.fromkeys(OUTCOME_FIELDS)}
    end = day + core.DAY
    if _input_snapshot(end) != metadata["inputs"]["data"]:
        raise ValueError("Settlement source differs from the scoring snapshot")
    data = core.load_data(Path(cache), end)
    candidates = core.eligible_day(data, day)
    _validate_candidates(queue, metadata["eligible_cards"], candidates)
    metrics = core.day_metrics(queue, candidates)
    return {**result, "status": "settled", **metrics}
