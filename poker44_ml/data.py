"""Poker44 public training benchmark client.

Downloads labeled chunk examples from the public benchmark API and caches them
locally. Each example is one scoring unit::

    {"chunk": [hand, ...], "label": 0|1, "split": "train"|"validation",
     "source_date": ..., "chunk_hash": ..., "chunk_index": ..., "batch_index": ...}

The label is taken from the chunk record's ``groundTruth`` array (1=bot,
0=human), positionally aligned with the ``chunks`` batches -- never read from
individual hand objects.

CLI::

    python -m poker44_ml.data --out data/benchmark_cache.joblib
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import requests

BASE_URL = "https://api.poker44.net/api/v1/benchmark"
# Server rejects large page sizes; this is the documented working default.
CHUNK_PAGE_LIMIT = 24


def _get(path: str, params: dict[str, Any], *, base_url: str = BASE_URL) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(f"{base_url}{path}", params=params, timeout=45)
            resp.raise_for_status()
            payload = resp.json()
            if not payload.get("success"):
                raise RuntimeError(f"benchmark API returned success=false: {payload}")
            return payload["data"]
        except Exception as exc:  # pragma: no cover - network resilience
            last_exc = exc
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"benchmark API request failed: {path} {params}") from last_exc


def list_release_dates(*, base_url: str = BASE_URL) -> list[str]:
    dates: list[str] = []
    before: str | None = None
    while True:
        params: dict[str, Any] = {"limit": 100}
        if before:
            params["before"] = before
        data = _get("/releases", params, base_url=base_url)
        releases = data.get("releases") or []
        if not releases:
            break
        for rel in releases:
            source_date = rel.get("sourceDate")
            if source_date and source_date not in dates:
                dates.append(source_date)
        before = releases[-1].get("sourceDate")
        if len(releases) < 100:
            break
    return sorted(set(dates))


def fetch_chunk_records(source_date: str, *, base_url: str = BASE_URL) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"sourceDate": source_date, "limit": CHUNK_PAGE_LIMIT}
        if cursor:
            params["cursor"] = cursor
        data = _get("/chunks", params, base_url=base_url)
        records.extend(data.get("chunks") or [])
        cursor = data.get("nextCursor")
        if not cursor:
            break
    return records


def flatten_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for rec in records:
        batches = rec.get("chunks") or []
        labels = rec.get("groundTruth") or []
        split = rec.get("split") or (rec.get("metadata") or {}).get("split") or "train"
        for batch_index, (batch, label) in enumerate(zip(batches, labels)):
            examples.append(
                {
                    "chunk": batch,
                    "label": int(label),
                    "split": str(split),
                    "source_date": rec.get("sourceDate"),
                    "chunk_hash": rec.get("chunkHash"),
                    "chunk_index": rec.get("chunkIndex"),
                    "batch_index": batch_index,
                    "release_version": rec.get("releaseVersion"),
                }
            )
    return examples


def download(*, base_url: str = BASE_URL, verbose: bool = True) -> list[dict[str, Any]]:
    dates = list_release_dates(base_url=base_url)
    if verbose:
        print(f"benchmark: {len(dates)} release dates ({dates[0]}..{dates[-1]})")
    examples: list[dict[str, Any]] = []
    for source_date in dates:
        ex = flatten_records(fetch_chunk_records(source_date, base_url=base_url))
        examples.extend(ex)
        if verbose:
            pos = sum(e["label"] for e in ex)
            print(f"  {source_date}: {len(ex):>4} examples ({pos} bot / {len(ex) - pos} human)")
    return examples


def load_cache(cache_path: str | Path) -> list[dict[str, Any]]:
    return list(joblib.load(cache_path)["examples"])


def load_or_download(
    cache_path: str | Path,
    *,
    refresh: bool = False,
    base_url: str = BASE_URL,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    path = Path(cache_path)
    if path.exists() and not refresh:
        return load_cache(path)
    examples = download(base_url=base_url, verbose=verbose)
    save_cache(examples, path)
    return examples


def save_cache(examples: list[dict[str, Any]], cache_path: str | Path) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "n_examples": len(examples),
        "n_bot": sum(e["label"] for e in examples),
        "dates": sorted({e["source_date"] for e in examples if e.get("source_date")}),
    }
    joblib.dump({"examples": examples, "meta": meta}, path, compress=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Poker44 benchmark cache.")
    parser.add_argument("--out", default="data/benchmark_cache.joblib")
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()
    examples = download(base_url=args.base_url)
    save_cache(examples, args.out)
    pos = sum(e["label"] for e in examples)
    print(f"\nSaved {len(examples)} examples -> {args.out} ({pos} bot / {len(examples) - pos} human)")


if __name__ == "__main__":
    main()
