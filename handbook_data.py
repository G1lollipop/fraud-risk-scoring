"""Read the pinned daily partitions published with the Fraud Detection Handbook."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent
REVISION = "6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a"
BASE_URL = f"https://raw.githubusercontent.com/Fraud-Detection-Handbook/simulated-data-raw/{REVISION}/data"
COLUMNS = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_FRAUD"]


def read_days(cache=ROOT / "data/raw", manifest=ROOT / "data/sha256.json", *,
              additional_manifests=(), dates=None):
    checksums = json.loads(manifest.read_text())
    for extra in additional_manifests:
        for date, digest in json.loads(extra.read_text()).items():
            if date in checksums and checksums[date] != digest:
                raise ValueError(f"Conflicting checksums for {date} in {extra}")
            checksums[date] = digest
    if dates is not None:
        requested = [day.date().isoformat() for day in dates]
        missing = [date for date in requested if date not in checksums]
        if missing:
            raise ValueError(f"Missing checksums for requested dates {missing[0]} to {missing[-1]}")
        checksums = {date: checksums[date] for date in requested}
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for date, digest in sorted(checksums.items()):
        path = cache / f"{date}.pkl"
        cached = path.is_file()
        if cached:
            payload = path.read_bytes()
        else:
            with urlopen(f"{BASE_URL}/{path.name}", timeout=60) as response:
                payload = response.read()
        # Only deserialize bytes matching the official snapshot recorded in this repo.
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}. Remove the invalid file and retry.")
        if not cached:
            with NamedTemporaryFile(dir=cache, delete=False) as temp:
                temp.write(payload)
            os.replace(temp.name, path)
        frame = pd.read_pickle(io.BytesIO(payload))[COLUMNS].copy()
        if frame.empty or not frame.TX_DATETIME.dt.normalize().eq(pd.Timestamp(date)).all():
            raise ValueError(f"Unexpected partition dates in {path}")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data.TRANSACTION_ID.duplicated().any() or data.isna().any().any():
        raise ValueError("Duplicate transaction ID or missing input field")
    if not data.TX_FRAUD.isin([0, 1]).all():
        raise ValueError("Expected binary fraud labels")
    data[["CUSTOMER_ID", "TERMINAL_ID"]] = data[["CUSTOMER_ID", "TERMINAL_ID"]].astype("int64")
    return data
