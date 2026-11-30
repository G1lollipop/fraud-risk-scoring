"""Compare two frozen logistic models over a configurable chronological replay."""

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from baseline import (
    BUDGET, DAY, DELAY, EVENT_COLUMNS, TEST_END, TEST_START, TRAIN_START,
    delayed_labels, evaluate, features, fit_model, review_days,
)
from handbook_data import REVISION, ROOT, read_days

HOLDOUT_START = TEST_END
HOLDOUT_END = HOLDOUT_START + 14 * DAY
TRAIN_LOOKBACK = 35 * DAY


def relative_amount(events):
    dates = events.TX_DATETIME.dt.normalize()
    ratios = pd.Series(1.0, index=events.index, name="relative_amount")
    for day, today in events.groupby(dates):
        history = events.loc[(dates >= day - 7 * DAY) & (dates < day)]
        ratios.loc[today.index] = relative_amount_for_day(today, history)
    return ratios


def relative_amount_for_day(today, history):
    ratios = pd.Series(1.0, index=today.index, name="relative_amount")
    if history.empty:
        return ratios
    medians = history.groupby("CUSTOMER_ID").TX_AMOUNT.median()
    denominator = today.CUSTOMER_ID.map(medians)
    denominator = denominator.where(denominator > 0, history.TX_AMOUNT.median())
    valid = denominator > 0
    ratios.loc[valid] = today.TX_AMOUNT[valid] / denominator[valid]
    return ratios


def history_features(events):
    return features(events).assign(relative_amount=events.relative_amount)


def calendar_day(value):
    if isinstance(value, str):
        parsed = date.fromisoformat(value)
        if value != parsed.isoformat():
            raise ValueError("Expected a YYYY-MM-DD date")
        value = parsed
    if not isinstance(value, date):
        raise ValueError("Expected a YYYY-MM-DD date")
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tz is not None or timestamp != timestamp.normalize():
        raise ValueError("Expected a timezone-naive date at midnight")
    return timestamp


def run(cache, output, *, train_cutoff=TEST_START, score_start=HOLDOUT_START, score_end=HOLDOUT_END):
    train_cutoff, score_start, score_end = map(calendar_day, (train_cutoff, score_start, score_end))
    if not train_cutoff <= score_start < score_end:
        raise ValueError("Expected train_cutoff <= score_start < score_end (exclusive)")
    train_start = train_cutoff - TRAIN_LOOKBACK
    if train_start < TRAIN_START:
        raise ValueError(f"Training window starts before the first data partition ({TRAIN_START.date()})")
    dates = pd.date_range(TRAIN_START, score_end, inclusive="left")
    data = read_days(cache, additional_manifests=(ROOT / "data/holdout_sha256.json",), dates=dates)
    events = data[EVENT_COLUMNS].copy()
    events["relative_amount"] = relative_amount(events)
    labels = delayed_labels(data)
    days = pd.date_range(score_start, score_end, inclusive="left")
    queues = {}
    for name, feature_fn in [("baseline", features), ("with_history", history_features)]:
        model, train_rows, train_frauds = fit_model(
            events, labels, train_cutoff, feature_fn, train_start=train_start
        )
        queues[name], eligible_counts = review_days(events, labels, model, days, feature_fn)

    daily = pd.DataFrame({"eligible_cards": eligible_counts}, index=days.rename("date"))
    summary = {
        "train_transactions": train_rows, "train_fraud_transactions": train_frauds,
        "train_cutoff": str(train_cutoff.date()), "train_start": str(train_start.date()),
        "train_end_exclusive": str((train_cutoff - DELAY).date()),
        "score_start": str(score_start.date()), "score_end_exclusive": str(score_end.date()),
        "data_start": str(TRAIN_START.date()), "data_revision": REVISION,
        "holdout_start": str(days[0].date()), "holdout_last_day": str(days[-1].date()),
        "holdout_transactions": int(((data.TX_DATETIME >= score_start) & (data.TX_DATETIME < score_end)).sum()),
        "test_days": len(days), "daily_budget": BUDGET,
    }
    for name, queue in queues.items():
        metrics = evaluate(queue, data, days)
        if not metrics.reviewed_cards.eq(daily.eligible_cards.clip(upper=BUDGET)).all():
            raise ValueError(f"{name} did not review the expected number of cards")
        hits = metrics.fraud_cards_hit
        daily[name + "_hits"] = hits
        summary[name] = {
            "reviewed_card_days": len(queue), "fraud_card_days_hit": int(hits.sum()),
            "mean_daily_hits": float(hits.mean()),
            "card_precision_at_100": float(hits.sum() / len(queue)) if len(queue) else None,
        }
    daily["additional_hits"] = daily.with_history_hits - daily.baseline_hits
    summary["mean_additional_hits_per_day"] = float(daily.additional_hits.mean())
    output.mkdir(parents=True, exist_ok=True)
    for name, queue in queues.items():
        queue.to_csv(output / f"{name}_queue.csv", index=False)
    daily.to_csv(output / "daily_metrics.csv")
    report = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(daily.to_string())
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, help="Output directory (defaults to a path under results)")
    parser.add_argument("--train-cutoff", type=calendar_day, default=TEST_START, metavar="YYYY-MM-DD",
                        help="Training cutoff at midnight (default 2018-05-06)")
    parser.add_argument("--score-start", type=calendar_day, default=HOLDOUT_START, metavar="YYYY-MM-DD",
                        help="First scoring day (default 2018-05-20)")
    parser.add_argument("--score-end", type=calendar_day, default=HOLDOUT_END, metavar="YYYY-MM-DD",
                        help="Exclusive scoring end (default 2018-06-03)")
    args = parser.parse_args()
    output = args.output
    if output is None:
        window = (args.train_cutoff, args.score_start, args.score_end)
        name = "history_holdout"
        if window != (TEST_START, HOLDOUT_START, HOLDOUT_END):
            cutoff, start, end = (day.date() for day in window)
            name += f"_train-{cutoff}_score-{start}-{end}"
        output = ROOT / "results" / name
    try:
        run(args.cache, output, train_cutoff=args.train_cutoff,
            score_start=args.score_start, score_end=args.score_end)
    except ValueError as error:
        parser.error(str(error))
