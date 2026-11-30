"""Verify a development day, inspect changed reviews, and plot final paired results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from handbook_data import REVISION, ROOT
from .core import (
    BUDGET, DAY, DELAY, STRATEGIES, build_features, load_data, score_day, train_model,
)
from .experiments import FINAL_WINDOWS


def independent_outcomes(raw, day):
    close = day + DAY
    today = raw.loc[raw.TX_DATETIME.ge(day) & raw.TX_DATETIME.lt(close)]
    known = set(raw.loc[
        raw.TX_FRAUD.eq(1) & raw.TX_DATETIME.lt(close - DELAY), "CUSTOMER_ID"
    ])
    active = set(today.CUSTOMER_ID)
    eligible = active - known
    fraud = today.loc[today.TX_FRAUD.eq(1) & today.CUSTOMER_ID.isin(eligible)]
    return today, active, eligible, set(fraud.CUSTOMER_ID)


def audited_metrics(today, eligible, fraud_cards, queue):
    reviewed = set(queue.CUSTOMER_ID)
    if len(queue) != len(reviewed) or len(reviewed) != min(BUDGET, len(eligible)):
        raise ValueError("Unexpected review budget or duplicate card")
    if not reviewed <= eligible or queue["rank"].tolist() != list(range(1, len(queue) + 1)):
        raise ValueError("Queue includes an ineligible card or invalid ranks")
    transactions = today.set_index("TRANSACTION_ID")
    if transactions.loc[queue.TRANSACTION_ID, "CUSTOMER_ID"].tolist() != queue.CUSTOMER_ID.tolist():
        raise ValueError("Representative transaction does not belong to the reviewed card")
    hits = len(reviewed & fraud_cards)
    return {
        "eligible_cards": len(eligible),
        "eligible_fraud_cards": len(fraud_cards),
        "reviewed_cards": len(reviewed),
        "fraud_cards_hit": hits,
        "precision": hits / len(reviewed) if reviewed else None,
        "coverage": hits / len(fraud_cards) if fraud_cards else None,
    }


def choose_case_day(raw, queues, comparison):
    """Prefer the first development date with an exclusive hit in each direction."""
    best = None
    for day, day_queues in queues.groupby("date", sort=True):
        _, _, _, fraud_cards = independent_outcomes(raw, day)
        baseline = set(day_queues.loc[day_queues.strategy.eq("R1"), "CUSTOMER_ID"]) & fraud_cards
        alternative = set(
            day_queues.loc[day_queues.strategy.eq(comparison), "CUSTOMER_ID"]
        ) & fraud_cards
        score = bool(alternative - baseline) + bool(baseline - alternative)
        if best is None or score > best[0]:
            best = score, day, alternative - baseline, baseline - alternative
        if score == 2:
            break
    if best is None:
        raise ValueError("No development queues")
    return best[1:]


def enriched_ranks(raw, day, window_start, comparison, today, eligible, fraud_cards):
    features = build_features(raw, [day])
    representative_features = features.set_index("TRANSACTION_ID")
    history = raw.loc[raw.TX_DATETIME.ge(day - 7 * DAY) & raw.TX_DATETIME.lt(day)]
    customer_median = history.groupby("CUSTOMER_ID").TX_AMOUNT.median()
    terminal_history = raw.loc[
        raw.TX_DATETIME.ge(day - 14 * DAY)
        & raw.TX_DATETIME.lt(day - 7 * DAY)
        & (raw.TX_DATETIME + DELAY).lt(day)
    ]
    terminals = terminal_history.groupby("TERMINAL_ID").TX_FRAUD.agg(["size", "sum"])
    global_rate = terminal_history.TX_FRAUD.mean() if len(terminal_history) else 0.0
    ranks = {}
    for strategy in ("R1", comparison):
        model, _, _ = train_model(raw, window_start, strategy)
        rank, eligible_count = score_day(raw, day, strategy, model, featured=features,
                                         budget=len(eligible))
        if eligible_count != len(eligible) or set(rank.CUSTOMER_ID) != eligible:
            raise ValueError(f"{strategy} ranked a different set of candidates")
        rank = rank.join(
            representative_features[["TERMINAL_ID", "relative_amount", "terminal_volume",
                                     "terminal_fraud_rate"]], on="TRANSACTION_ID"
        ).join(today.set_index("TRANSACTION_ID")[["TX_DATETIME", "TX_AMOUNT", "TX_FRAUD"]],
               on="TRANSACTION_ID")
        rank["terminal_history_transactions"] = rank.TERMINAL_ID.map(terminals["size"]).fillna(0).astype(int)
        rank["terminal_history_fraud_transactions"] = rank.TERMINAL_ID.map(terminals["sum"]).fillna(0).astype(int)
        card_medians = rank.CUSTOMER_ID.map(customer_median)
        spending_reference = card_medians.where(card_medians.gt(0), history.TX_AMOUNT.median())
        ratios = (rank.TX_AMOUNT / spending_reference).where(spending_reference.gt(0), 1.0)
        np.testing.assert_allclose(rank.relative_amount, ratios, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(rank.terminal_volume, rank.terminal_history_transactions)
        np.testing.assert_allclose(
            rank.terminal_fraud_rate,
            (rank.terminal_history_fraud_transactions + 20 * global_rate)
            / (rank.terminal_history_transactions + 20),
            rtol=1e-12, atol=1e-12,
        )
        rank = rank.drop(columns="terminal_volume")
        rank["card_has_history"] = rank.CUSTOMER_ID.isin(history.CUSTOMER_ID)
        rank["terminal_has_history"] = rank.terminal_history_transactions.gt(0)
        rank["reviewed"] = rank["rank"].le(BUDGET)
        rank["fraud_card_day"] = rank.CUSTOMER_ID.isin(fraud_cards)
        rank["strategy"] = strategy
        ranks[strategy] = rank
    return ranks


def subgroup_metrics(ranks):
    rows = []
    for strategy, rank in ranks.items():
        for history in ("card_has_history", "terminal_has_history"):
            for has_history in (False, True):
                subgroup = rank.loc[rank[history].eq(has_history)]
                rows.append({
                    "date": rank.date.iloc[0],
                    "strategy": strategy,
                    "history": history,
                    "has_history": has_history,
                    "eligible_cards": len(subgroup),
                    "eligible_fraud_cards": int(subgroup.fraud_card_day.sum()),
                    "reviewed_cards": int(subgroup.reviewed.sum()),
                    "fraud_cards_hit": int((subgroup.reviewed & subgroup.fraud_card_day).sum()),
                })
    return pd.DataFrame(rows)


def development_evidence(cache, run):
    development = run / "development"
    queues = pd.read_csv(development / "review_queue.csv", parse_dates=["date"],
                         float_precision="round_trip")
    daily = pd.read_csv(development / "daily_metrics.csv", parse_dates=["date"])
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_strategy"]
    comparison = selected
    if selected == "R1":
        hits = daily.groupby("strategy").fraud_cards_hit.sum()
        comparison = max(("R2", "R3"), key=hits.__getitem__)
    raw = load_data(cache, daily.date.max() + DAY)
    day, alternative_only, baseline_only = choose_case_day(raw, queues, comparison)
    today, active, eligible, fraud = independent_outcomes(raw, day)
    day_queues = queues.loc[queues.date.eq(day)]
    day_metrics = daily.loc[daily.date.eq(day)].set_index("strategy")
    expected = day_metrics.rename(columns={
        "card_precision_at_100": "precision", "fraud_card_coverage": "coverage",
    })
    metrics = {}
    for strategy in STRATEGIES:
        queue = day_queues.loc[day_queues.strategy.eq(strategy)]
        actual = audited_metrics(today, eligible, fraud, queue)
        for name, value in actual.items():
            observed = expected.at[strategy, name]
            if value is None:
                if not pd.isna(observed):
                    raise ValueError(f"{strategy} expected an undefined value for {name}")
            elif not np.isclose(observed, value, rtol=1e-12, atol=1e-12):
                raise ValueError(f"{strategy} {name} differs from the raw outcome check")
        metrics[strategy] = actual

    window = day_queues.window.iloc[0]
    window_start = daily.loc[daily.window.eq(window), "date"].min()
    ranks = enriched_ranks(raw, day, window_start, comparison, today, eligible, fraud)
    cases = []
    for direction, cards in (("alternative_only", alternative_only), ("r1_only", baseline_only)):
        if cards:
            card = min(cards)
            fraud_ids = today.loc[
                today.CUSTOMER_ID.eq(card) & today.TX_FRAUD.eq(1), "TRANSACTION_ID"
            ]
            for rank in ranks.values():
                case = rank.loc[rank.CUSTOMER_ID.eq(card)].copy()
                case.insert(0, "direction", direction)
                case["fraud_transactions_on_card_day"] = "|".join(map(str, sorted(fraud_ids)))
                cases.append(case)
    for strategy, rank in ranks.items():
        cols = ["rank", "CUSTOMER_ID", "TRANSACTION_ID", "risk_score"]
        exported = day_queues.loc[day_queues.strategy.eq(strategy), cols].reset_index(drop=True)
        reproduced = rank.loc[rank.reviewed, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(reproduced, exported, check_exact=True, check_dtype=False)

    output = run / "evidence"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "date": day.date().isoformat(),
        "data_revision": REVISION,
        "window": window,
        "train_as_of": window_start.date().isoformat(),
        "transactions": len(today),
        "active_cards": len(active),
        "excluded_confirmed_cards": len(active - eligible),
        "daily_budget": BUDGET,
        "strategy_metrics": metrics,
        "selected_strategy": selected,
        "development_case_comparison": comparison,
        "r1_only_hit_cards": len(baseline_only),
        "alternative_only_hit_cards": len(alternative_only),
        "case_rule": "Use the earliest day with exclusive hits in both directions, or the "
                     "earliest day with the most available directions. Use the lowest card ID "
                     "in each available direction. All transactions are simulated.",
        "subgroups": "Card history is any transaction in [D-7d, D). Terminal history is "
                     "any mature label in [D-14d, D-7d) for the strategy's representative "
                     "transaction. Each history grouping partitions that strategy's eligible cards.",
    }
    (output / "development_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    case_rows = pd.concat(cases, ignore_index=True) if cases else ranks["R1"].iloc[:0].copy()
    if not cases:
        case_rows.insert(0, "direction", pd.Series(dtype=str))
        case_rows["fraud_transactions_on_card_day"] = pd.Series(dtype=str)
    case_rows.to_csv(output / "development_cases.csv", index=False)
    subgroup_metrics(ranks).to_csv(output / "development_subgroups.csv", index=False)


def final_chart(run):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import DateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_strategy"]
    daily = pd.read_csv(run / "final" / "daily_metrics.csv", parse_dates=["date"])
    hits = daily.pivot(index="date", columns="strategy", values="fraud_cards_hit").sort_index()
    expected_dates = pd.date_range(FINAL_WINDOWS[0][1], FINAL_WINDOWS[-1][2], inclusive="left")
    if not hits.index.equals(expected_dates) or hits[[selected, "R1"]].isna().any().any():
        raise ValueError("Expected both paired counts for all 28 final dates")
    delta = (hits[selected] - hits["R1"]).astype(int)
    cumulative = delta.cumsum()
    split = pd.Timestamp(FINAL_WINDOWS[1][1])
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axhline(0, color="#525e6c", linewidth=1, linestyle=(0, (3, 2)))
    ax.axvline(split - DAY / 2, color="#667382", linewidth=1)
    ax.plot(cumulative.index, cumulative, color="#075b91", linewidth=2.5,
            marker="o", markersize=3)
    ax.set_title(f"Cumulative net fraud-positive card-days | {selected} vs R1",
                 loc="left", fontweight="bold", pad=24)
    ax.text(0.25, 1.01, "Final A", transform=ax.transAxes, ha="center", color="#3c4956")
    ax.text(0.75, 1.01, "Final B", transform=ax.transAxes, ha="center", color="#3c4956")
    ax.set_ylabel("Cumulative net hits")
    ax.set_xlabel("Scoring date, 2018")
    ax.set_xticks(expected_dates[[0, 7, 14, 21, 27]])
    ax.xaxis.set_major_formatter(DateFormatter("%b %d"))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    output = run / "evidence"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "final_cumulative_net_hits.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "final"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--run", type=Path, default=ROOT / "results/forward_v1")
    args = parser.parse_args()
    if args.phase == "development":
        development_evidence(args.cache, args.run)
    else:
        final_chart(args.run)


if __name__ == "__main__":
    main()
