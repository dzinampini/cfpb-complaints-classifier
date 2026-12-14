"""Split the CFPB consumer complaint dataset chronologically into training,
validation, and testing sets without cross-split narrative leakage.

Splitting procedure:
1. Filter to rows with ``Narrative_Resolution == "Consistent label"`` (excluding
   ``"Majority label"`` narratives that had conflicting product labels).
2. Partition chronologically by ``Date received``:
   - Training:   Date received <= 2024-12-31
   - Validation: 2025-01-01 <= Date received <= 2025-06-30
   - Testing:    Date received >= 2025-07-01
3. Prevent cross-split text leakage by removing exact duplicate
   ``Consumer complaint narrative`` strings from later splits:
   - Validation drops any narrative that appeared in training.
   - Testing drops any narrative that appeared in training or validation.
   (Duplicate narratives occurring within the same split are preserved.)
4. Preserve all original columns and the original row order from the raw CSV.

Uses two-pass chunked streaming so the ~4 GB raw CSV can be processed with low
memory overhead.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / "data" / "raw" / "complaints_model_ready.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

DATE_COL = "Date received"
TEXT_COL = "Consumer complaint narrative"
RESOLUTION_COL = "Narrative_Resolution"
ALLOWED_RESOLUTION = "Consistent label"

DEFAULT_TRAIN_END = "2024-12-31"
DEFAULT_VAL_END = "2025-06-30"
DEFAULT_CHUNKSIZE = 100_000
MANIFEST_FILENAME = ".split_manifest.json"
OUTPUT_FILENAMES = ("training.csv", "validation.csv", "testing.csv")


def _file_fingerprint(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _split_inputs_fingerprint(raw_file: Path, train_end_str: str, val_end_str: str) -> dict:
    """Everything the split output depends on: raw CSV, cutoffs, and this script's code."""
    return {
        "raw_file": str(Path(raw_file).resolve()),
        "raw": _file_fingerprint(raw_file),
        "train_end": train_end_str,
        "val_end": val_end_str,
        "split_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def split_is_up_to_date(
    raw_file: Path = RAW_FILE,
    output_dir: Path = PROCESSED_DIR,
    train_end_str: str = DEFAULT_TRAIN_END,
    val_end_str: str = DEFAULT_VAL_END,
) -> bool:
    """True if the processed CSVs were produced by this exact split of this exact raw file.

    The split is deterministic, so regenerating unchanged inputs only rewrites ~3.6 GB of
    identical CSVs. The manifest records the raw file fingerprint, cutoffs, split code hash
    and the fingerprints of the written outputs (so edited/deleted outputs are detected).
    """
    manifest_path = Path(output_dir) / MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("inputs") != _split_inputs_fingerprint(raw_file, train_end_str, val_end_str):
            return False
        return all(
            manifest["outputs"].get(name) == _file_fingerprint(Path(output_dir) / name)
            for name in OUTPUT_FILENAMES
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write_split_manifest(raw_file: Path, output_dir: Path, train_end_str: str, val_end_str: str) -> None:
    manifest = {
        "inputs": _split_inputs_fingerprint(raw_file, train_end_str, val_end_str),
        "outputs": {name: _file_fingerprint(Path(output_dir) / name) for name in OUTPUT_FILENAMES},
    }
    (Path(output_dir) / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def hash_narratives(series: pd.Series) -> list[bytes]:
    """Return 128-bit BLAKE2b digests for exact narrative strings."""
    return [
        hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        for text in series
    ]


def collect_prior_split_hashes(
    raw_file: Path,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    chunksize: int,
) -> tuple[set[bytes], set[bytes]]:
    """Pass 1: collect exact narrative hashes seen in training and validation."""
    train_hashes: set[bytes] = set()
    val_hashes: set[bytes] = set()

    reader = pd.read_csv(
        raw_file,
        usecols=[DATE_COL, TEXT_COL, RESOLUTION_COL],
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
    )

    for chunk in reader:
        consistent = chunk[chunk[RESOLUTION_COL] == ALLOWED_RESOLUTION]
        if consistent.empty:
            continue

        dates = pd.to_datetime(consistent[DATE_COL], format="%Y-%m-%d", errors="coerce")
        train_mask = dates <= train_end
        val_mask = (dates > train_end) & (dates <= val_end)

        if train_mask.any():
            train_hashes.update(hash_narratives(consistent.loc[train_mask, TEXT_COL]))
        if val_mask.any():
            val_hashes.update(hash_narratives(consistent.loc[val_mask, TEXT_COL]))

    return train_hashes, val_hashes


def split_dataset(
    raw_file: Path = RAW_FILE,
    output_dir: Path = PROCESSED_DIR,
    train_end_str: str = DEFAULT_TRAIN_END,
    val_end_str: str = DEFAULT_VAL_END,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> None:
    """Split raw complaints CSV into training.csv, validation.csv, and testing.csv."""
    start_time = time.time()

    train_end = pd.Timestamp(train_end_str)
    val_end = pd.Timestamp(val_end_str)
    if val_end <= train_end:
        raise ValueError(
            f"val_end ({val_end_str}) must be strictly after train_end ({train_end_str})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_file = output_dir / "training.csv"
    val_file = output_dir / "validation.csv"
    test_file = output_dir / "testing.csv"

    print(f"Input file:  {raw_file}")
    print(f"Output dir:  {output_dir}")
    print(f"Cutoffs:     train <= {train_end.date()}, "
          f"validation <= {val_end.date()}, testing > {val_end.date()}")

    print("\nPass 1/2: Indexing training and validation narratives for leakage removal...")
    train_hashes, val_hashes = collect_prior_split_hashes(
        raw_file=raw_file,
        train_end=train_end,
        val_end=val_end,
        chunksize=chunksize,
    )
    train_or_val_hashes = train_hashes | val_hashes
    val_only_hashes = val_hashes - train_hashes
    print(f"  Unique training narratives:   {len(train_hashes):,}")
    print(f"  Unique validation narratives: {len(val_only_hashes):,} (excluding training overlap)")

    print("\nPass 2/2: Filtering, splitting, and writing output CSVs...")
    counts = {
        "raw": 0,
        "dropped_resolution": 0,
        "train_kept": 0,
        "val_before_dedup": 0,
        "val_dropped_leakage": 0,
        "val_kept": 0,
        "test_before_dedup": 0,
        "test_dropped_leakage": 0,
        "test_kept": 0,
    }
    test_unique_hashes: set[bytes] = set()

    wrote_header = {"train": False, "val": False, "test": False}
    manifest_path = output_dir / MANIFEST_FILENAME
    if manifest_path.exists():
        manifest_path.unlink()
    for out_path in (train_file, val_file, test_file):
        if out_path.exists():
            out_path.unlink()

    reader = pd.read_csv(
        raw_file,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
    )

    for chunk in reader:
        counts["raw"] += len(chunk)

        consistent_mask = chunk[RESOLUTION_COL] == ALLOWED_RESOLUTION
        counts["dropped_resolution"] += int((~consistent_mask).sum())
        consistent = chunk.loc[consistent_mask]
        if consistent.empty:
            continue

        dates = pd.to_datetime(consistent[DATE_COL], format="%Y-%m-%d", errors="coerce")

        # 1. Training: Date received <= train_end
        train_chunk = consistent.loc[dates <= train_end]
        if not train_chunk.empty:
            train_chunk.to_csv(
                train_file,
                mode="a" if wrote_header["train"] else "w",
                header=not wrote_header["train"],
                index=False,
            )
            wrote_header["train"] = True
            counts["train_kept"] += len(train_chunk)

        # 2. Validation: train_end < Date received <= val_end, excluding training narratives
        val_candidates = consistent.loc[(dates > train_end) & (dates <= val_end)]
        if not val_candidates.empty:
            counts["val_before_dedup"] += len(val_candidates)
            val_chunk_hashes = hash_narratives(val_candidates[TEXT_COL])
            keep_mask = [h not in train_hashes for h in val_chunk_hashes]
            val_chunk = val_candidates.loc[keep_mask]
            counts["val_dropped_leakage"] += len(val_candidates) - len(val_chunk)
            if not val_chunk.empty:
                val_chunk.to_csv(
                    val_file,
                    mode="a" if wrote_header["val"] else "w",
                    header=not wrote_header["val"],
                    index=False,
                )
                wrote_header["val"] = True
                counts["val_kept"] += len(val_chunk)

        # 3. Testing: Date received > val_end, excluding training & validation narratives
        test_candidates = consistent.loc[dates > val_end]
        if not test_candidates.empty:
            counts["test_before_dedup"] += len(test_candidates)
            test_chunk_hashes = hash_narratives(test_candidates[TEXT_COL])
            keep_mask = [h not in train_or_val_hashes for h in test_chunk_hashes]
            test_chunk = test_candidates.loc[keep_mask]
            counts["test_dropped_leakage"] += len(test_candidates) - len(test_chunk)
            if not test_chunk.empty:
                test_unique_hashes.update(
                    h for h, keep in zip(test_chunk_hashes, keep_mask) if keep
                )
                test_chunk.to_csv(
                    test_file,
                    mode="a" if wrote_header["test"] else "w",
                    header=not wrote_header["test"],
                    index=False,
                )
                wrote_header["test"] = True
                counts["test_kept"] += len(test_chunk)

    _write_split_manifest(raw_file, output_dir, train_end_str, val_end_str)

    elapsed = time.time() - start_time
    total_kept = counts["train_kept"] + counts["val_kept"] + counts["test_kept"]

    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)
    print(f"Raw records read:                  {counts['raw']:,}")
    print(f"Dropped (non-Consistent label):    {counts['dropped_resolution']:,}")
    print(f"Training records (<= {train_end.date()}):  {counts['train_kept']:,} "
          f"({len(train_hashes):,} unique narratives)")
    print(f"Validation records (<= {val_end.date()}): {counts['val_kept']:,} "
          f"(dropped {counts['val_dropped_leakage']:,} seen in training; "
          f"{len(val_only_hashes):,} unique narratives)")
    print(f"Testing records (> {val_end.date()}):     {counts['test_kept']:,} "
          f"(dropped {counts['test_dropped_leakage']:,} seen in training/validation; "
          f"{len(test_unique_hashes):,} unique narratives)")
    print(f"Total processed records:           {total_kept:,}")
    print(f"Elapsed time:                      {elapsed:.1f}s")
    print("\nSaved files:")
    print(f"  {train_file}")
    print(f"  {val_file}")
    print(f"  {test_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chronologically split CFPB complaints into train/val/test without narrative leakage."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_FILE,
        help=f"Path to raw complaints CSV (default: {RAW_FILE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help=f"Directory to write training.csv, validation.csv, and testing.csv (default: {PROCESSED_DIR})",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default=DEFAULT_TRAIN_END,
        help=f"Inclusive end date (YYYY-MM-DD) for training set (default: {DEFAULT_TRAIN_END})",
    )
    parser.add_argument(
        "--val-end",
        type=str,
        default=DEFAULT_VAL_END,
        help=f"Inclusive end date (YYYY-MM-DD) for validation set (default: {DEFAULT_VAL_END})",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNKSIZE,
        help=f"Rows per streaming chunk (default: {DEFAULT_CHUNKSIZE})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        raw_file=args.input,
        output_dir=args.output_dir,
        train_end_str=args.train_end,
        val_end_str=args.val_end,
        chunksize=args.chunksize,
    )
