"""Command-line entry point for daily fraud risk batch scoring."""

import argparse
import json
from pathlib import Path

from .batch import (
    DEFAULT_CACHE, DEFAULT_SELECTION, DEFAULT_STORE,
    evaluate_command, score_command, train_command,
)
from .core import STRATEGIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit and publish a versioned strategy")
    train.add_argument("--as-of", required=True)
    train.add_argument("--strategy", choices=STRATEGIES)
    train.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    score = commands.add_parser("score-day", help="Publish one daily card review queue")
    score.add_argument("--date", required=True)
    score.add_argument("--model", required=True, metavar="MODEL_ID")
    evaluate = commands.add_parser("evaluate", help="Settle the queue when the day's labels are mature")
    evaluate.add_argument("--run", required=True, metavar="RUN_ID")
    evaluate.add_argument("--as-of", required=True)
    for command in (train, score, evaluate):
        command.add_argument("--store", type=Path, default=DEFAULT_STORE)
        command.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    kwargs = {"store": args.store, "cache": args.cache}
    try:
        if args.command == "train":
            result = train_command(args.as_of, strategy=args.strategy, selection=args.selection, **kwargs)
        elif args.command == "score-day":
            result = score_command(args.date, args.model, **kwargs)
        else:
            result = evaluate_command(args.run, args.as_of, **kwargs)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, EOFError) as error:
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()
