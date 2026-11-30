"""Run one frozen logistic regression model on a chronological card-review replay."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from handbook_data import ROOT, read_days

TRAIN_START = pd.Timestamp("2018-04-01")
TEST_START = pd.Timestamp("2018-05-06")
TEST_END = pd.Timestamp("2018-05-20")  # exclusive
DELAY = pd.Timedelta(days=7)
DAY = pd.Timedelta(days=1)
BUDGET = 100
EVENT_COLUMNS = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT"]


def features(events):
    time = events.TX_DATETIME.dt
    return pd.DataFrame({
        "amount": events.TX_AMOUNT,
        "night": time.hour.lt(6).astype(int),
        "weekend": time.dayofweek.ge(5).astype(int),
    })


def released_labels(labels, cutoff):
    """Snapshot immediately before a boundary. Labels arriving at cutoff belong to the next interval."""
    return labels.loc[labels.available_at < cutoff]


def fit_model(events, labels, cutoff, feature_fn=features, *, train_start=TRAIN_START):
    mature = released_labels(labels, cutoff)
    train = events.loc[events.TX_DATETIME >= train_start].merge(
        mature[["TRANSACTION_ID", "TX_FRAUD"]], on="TRANSACTION_ID", validate="one_to_one"
    )
    model = logistic_model()
    model.fit(feature_fn(train), train.TX_FRAUD)
    return model, len(train), int(train.TX_FRAUD.sum())


def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=500))


def rank_cards(events, model, known_cards, budget=BUDGET, feature_fn=features):
    """One day's unlabeled events -> up to budget unique, eligible cards."""
    candidates = events.loc[~events.CUSTOMER_ID.isin(known_cards)]
    scores = (
        model.predict_proba(feature_fn(candidates))[:, 1] if len(candidates) else []
    )
    return rank_scored_cards(candidates, scores, budget)


def rank_scored_cards(events, scores, budget=BUDGET):
    candidates = events.assign(risk_score=scores)
    ordered = candidates.sort_values(
        ["risk_score", "CUSTOMER_ID", "TRANSACTION_ID"], ascending=[False, True, True]
    )
    cards = ordered.drop_duplicates("CUSTOMER_ID")
    queue = cards.head(budget)[["CUSTOMER_ID", "TRANSACTION_ID", "risk_score"]].copy()
    queue.insert(0, "rank", range(1, len(queue) + 1))
    return queue, len(cards)


def confirmed_cards(labels, cutoff):
    visible = released_labels(labels, cutoff)
    return visible.loc[visible.TX_FRAUD.eq(1), "CUSTOMER_ID"]


def evaluate(queues, outcomes, test_days):
    """Join retrospective outcomes only after all daily queues have been frozen."""
    fraud = outcomes.loc[outcomes.TX_FRAUD.eq(1), ["TX_DATETIME", "CUSTOMER_ID"]].copy()
    fraud["date"] = fraud.TX_DATETIME.dt.normalize()
    fraud_cards = fraud[["date", "CUSTOMER_ID"]].drop_duplicates()
    hits = queues.merge(fraud_cards, on=["date", "CUSTOMER_ID"], validate="one_to_one")
    daily = pd.DataFrame(index=pd.DatetimeIndex(test_days, name="date"))
    daily["reviewed_cards"] = queues.groupby("date").size().reindex(daily.index, fill_value=0)
    daily["fraud_cards_hit"] = hits.groupby("date").size().reindex(daily.index, fill_value=0)
    return daily


def review_days(events, labels, model, test_days, feature_fn=features):
    queues, eligible_counts = [], []
    for day in test_days:
        close = day + DAY
        known_cards = confirmed_cards(labels, close)
        today = events.loc[(events.TX_DATETIME >= day) & (events.TX_DATETIME < close)]
        queue, count = rank_cards(today, model, known_cards, feature_fn=feature_fn)
        queue.insert(0, "date", day)
        queues.append(queue)
        eligible_counts.append(count)

    return pd.concat(queues, ignore_index=True), eligible_counts


def delayed_labels(data):
    return data[["TRANSACTION_ID", "CUSTOMER_ID", "TX_FRAUD"]].assign(
        available_at=data.TX_DATETIME + DELAY
    )


def run(cache, output):
    data = read_days(cache)
    expected = pd.date_range(TRAIN_START, TEST_END, inclusive="left")
    if set(data.TX_DATETIME.dt.normalize()) != set(expected):
        raise ValueError("Expected one complete partition for each train, gap and test day")
    events = data[EVENT_COLUMNS]
    labels = delayed_labels(data)
    model, train_rows, train_frauds = fit_model(events, labels, TEST_START)
    test_days = pd.date_range(TEST_START, TEST_END, inclusive="left")
    reviews, eligible_counts = review_days(events, labels, model, test_days)
    daily = evaluate(reviews, data, test_days)
    daily.insert(0, "eligible_cards", eligible_counts)
    summary = {
        "train_transactions": train_rows, "train_fraud_transactions": train_frauds,
        "test_transactions_before_filter": int((events.TX_DATETIME >= TEST_START).sum()),
        "test_days": len(daily), "budget": BUDGET,
        "reviewed_card_days": int(daily.reviewed_cards.sum()),
        "fraud_card_days_hit": int(daily.fraud_cards_hit.sum()),
        "mean_daily_fraud_cards_hit": float(daily.fraud_cards_hit.mean()),
    }
    output.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(output / "review_queue.csv", index=False)
    daily.to_csv(output / "daily_metrics.csv")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    joblib.dump(model, output / "model.joblib")
    print(daily.to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.cache, args.output)
