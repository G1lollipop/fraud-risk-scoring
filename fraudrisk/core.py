"""Point-in-time features, model fitting, and daily card review."""

from time import perf_counter

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from baseline import BUDGET, DAY, DELAY, EVENT_COLUMNS, TRAIN_START, features, logistic_model, rank_scored_cards
from compare_history import TRAIN_LOOKBACK, calendar_day, relative_amount_for_day
from handbook_data import ROOT, read_days

SOURCE_MANIFESTS = tuple(
    ROOT / "data" / name for name in (
        "sha256.json", "holdout_sha256.json", "development_sha256.json", "final_sha256.json",
    )
)
STRATEGIES = ("R0", "R1", "R2", "R3")
HISTORY_FEATURES = ("amount", "night", "weekend", "relative_amount")
TERMINAL_FEATURES = ("terminal_volume", "terminal_fraud_rate")
FEATURE_COLUMNS = {
    "R0": ("amount",),
    "R1": HISTORY_FEATURES,
    "R2": HISTORY_FEATURES + TERMINAL_FEATURES,
    "R3": HISTORY_FEATURES + TERMINAL_FEATURES,
}
TERMINAL_PRIOR_WEIGHT = 20
TREE_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "early_stopping": False,
    "random_state": 42,
}


def load_data(cache, end_exclusive):
    end_exclusive = calendar_day(end_exclusive)
    if end_exclusive <= TRAIN_START:
        raise ValueError("Expected data end after the first partition")
    extensions = tuple(
        path for path, first_day in zip(SOURCE_MANIFESTS[1:], (
            "2018-05-20", "2018-06-03", "2018-07-15",
        ))
        if pd.Timestamp(first_day) < end_exclusive
    )
    return read_days(
        cache, manifest=SOURCE_MANIFESTS[0], additional_manifests=extensions,
        dates=pd.date_range(TRAIN_START, end_exclusive, inclusive="left"),
    )


def terminal_features(today, mature_history):
    aggregates = mature_history.groupby("TERMINAL_ID").TX_FRAUD.agg(["size", "sum"])
    volume = today.TERMINAL_ID.map(aggregates["size"]).fillna(0).astype(int)
    frauds = today.TERMINAL_ID.map(aggregates["sum"]).fillna(0)
    global_rate = mature_history.TX_FRAUD.mean() if len(mature_history) else 0.0
    rate = (frauds + TERMINAL_PRIOR_WEIGHT * global_rate) / (volume + TERMINAL_PRIOR_WEIGHT)
    return pd.DataFrame({"terminal_volume": volume, "terminal_fraud_rate": rate})


def build_features(data, days, *, terminal=True):
    """Build features only for requested days, retaining the original row index."""
    days = sorted(set(map(calendar_day, days)))
    timestamps = data.TX_DATETIME
    frames = []
    for day in days:
        today = data.loc[(timestamps >= day) & (timestamps < day + DAY), EVENT_COLUMNS]
        history = data.loc[(timestamps >= day - DELAY) & (timestamps < day)]
        computed = features(today).assign(relative_amount=relative_amount_for_day(today, history))
        if terminal:
            # Timestamp < D - DELAY also requires label availability strictly before D.
            mature = data.loc[(timestamps >= day - 2 * DELAY) & (timestamps < day - DELAY)]
            computed = computed.join(terminal_features(today, mature))
        frames.append(today.join(computed))
    if frames:
        return pd.concat(frames)
    empty = data.loc[data.index[:0], EVENT_COLUMNS]
    columns = HISTORY_FEATURES + TERMINAL_FEATURES if terminal else HISTORY_FEATURES
    return empty.assign(**{column: pd.Series(dtype=float) for column in columns})


def train_model(data, as_of, strategy, *, featured=None):
    as_of = calendar_day(as_of)
    model_features = FEATURE_COLUMNS[strategy]
    start, end = as_of - TRAIN_LOOKBACK, as_of - DELAY
    if start < TRAIN_START:
        raise ValueError(f"Training window starts before the first partition ({TRAIN_START.date()})")
    train = data.loc[(data.TX_DATETIME >= start) & (data.TX_DATETIME < end)]
    if strategy == "R0":
        return None, len(train), int(train.TX_FRAUD.sum())
    if featured is None:
        featured = build_features(
            data, pd.date_range(start, end, inclusive="left"), terminal=strategy in ("R2", "R3"),
        )
    inputs = featured.loc[train.index, list(model_features)]
    if strategy == "R3":
        model = HistGradientBoostingClassifier(**TREE_PARAMS)
        with threadpool_limits(limits=1):
            model.fit(inputs, train.TX_FRAUD)
    else:
        model = logistic_model()
        model.fit(inputs, train.TX_FRAUD)
    return model, len(train), int(train.TX_FRAUD.sum())


def eligible_day(data, day):
    day = calendar_day(day)
    close = day + DAY
    timestamps = data.TX_DATETIME
    confirmed = data.loc[(timestamps < close - DELAY) & data.TX_FRAUD.eq(1), "CUSTOMER_ID"]
    return data.loc[(timestamps >= day) & (timestamps < close) & ~data.CUSTOMER_ID.isin(confirmed)]


def score_day(data, day, strategy, model, *, featured=None, candidates=None, budget=BUDGET, timings=None):
    day = calendar_day(day)
    model_features = FEATURE_COLUMNS[strategy]
    if candidates is None:
        candidates = eligible_day(data, day)
    if strategy != "R0" and len(candidates):
        if featured is None:
            featured = build_features(data, [day], terminal=strategy in ("R2", "R3"))
        inputs = featured.loc[candidates.index, list(model_features)]

    start = perf_counter()
    if strategy == "R0":
        scores = candidates.TX_AMOUNT.to_numpy()
    elif candidates.empty:
        scores = []
    elif strategy == "R3":
        with threadpool_limits(limits=1):
            scores = model.predict_proba(inputs)[:, 1]
    else:
        scores = model.predict_proba(inputs)[:, 1]
    predicted = perf_counter()
    queue, eligible_count = rank_scored_cards(candidates[EVENT_COLUMNS], scores, budget)
    queue.insert(0, "date", day)
    if timings is not None:
        timings["prediction_seconds"] = predicted - start
        timings["ranking_seconds"] = perf_counter() - predicted
    return queue, eligible_count


def day_metrics(queue, candidates):
    fraud_cards = candidates.loc[candidates.TX_FRAUD.eq(1), "CUSTOMER_ID"].unique()
    hits = int(queue.CUSTOMER_ID.isin(fraud_cards).sum())
    reviewed = len(queue)
    return {
        "eligible_cards": int(candidates.CUSTOMER_ID.nunique()),
        "reviewed_cards": reviewed,
        "fraud_cards_hit": hits,
        "eligible_fraud_cards": len(fraud_cards),
        "card_precision_at_100": hits / reviewed if reviewed else None,
        "fraud_card_coverage": hits / len(fraud_cards) if len(fraud_cards) else None,
    }
