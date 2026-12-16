"""
Checks the actual files under data/raw/<source>_raw/ against the spec in
data/raw/MANIFEST.md, without touching anything on disk. Meant to be re-run
any time -- e.g. right before submitting a multi-hour cluster job -- to catch
a missing year or an unexpectedly-named file before
scripts/create_miso_indices.py is already partway through an 8,000+-file run.

Reuses scripts/create_miso_indices.py's own SOURCE_CONFIG, START_YEAR,
END_YEAR, and find_files_by_year() directly (by importing it as a module --
its `if __name__ == "__main__":` guard makes that safe) rather than
duplicating the file-naming pattern and analysis period here, so this check
can never silently drift from what the real training script actually does.

Usage:
    python scripts/check_raw_manifest.py --from GPCP
    python scripts/check_raw_manifest.py --from IMERG
    python scripts/check_raw_manifest.py --from ALL
    python scripts/check_raw_manifest.py --from GPCP --input-dir /path/to/gpcp_raw
"""
from __future__ import annotations

import argparse
import calendar
import fnmatch
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(REPO_ROOT))

LOG_FILE = REPO_ROOT / "logs" / "check_raw_manifest.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# Configure logging *before* importing create_miso_indices: that module calls
# logging.basicConfig() itself at import time (to set up its own
# miso_indices.log), but basicConfig() is a no-op once the root logger
# already has handlers. Setting ours up first means this script gets its own
# log file instead of silently appending to miso_indices.log on every run,
# even though it never actually touches the training pipeline.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

from create_miso_indices import (  # noqa: E402
    SOURCE_CONFIG,
    START_YEAR,
    END_YEAR,
    find_files_by_year,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check data/raw/<source>_raw/ against data/raw/MANIFEST.md."
    )
    parser.add_argument(
        "--from",
        dest="source",
        required=True,
        choices=list(SOURCE_CONFIG.keys()) + ["ALL"],
        type=str.upper,
        help="Dataset source to check: GPCP, IMERG, or ALL.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Path to the raw data for the chosen source. Defaults to each "
             "source's SOURCE_CONFIG default_dir. Only valid with a single "
             "--from source, not ALL.",
    )
    args = parser.parse_args()
    if args.input_dir is not None and args.source == "ALL":
        raise SystemExit("--input-dir can only be used with a single --from source, not ALL.")
    return args


def expected_count(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def find_stray_files(source: str, input_dir: Path) -> list:
    """Files under input_dir that don't match the source's expected file
    pattern -- harmless to the training script (its glob simply never
    matches them), but worth surfacing so they don't go unnoticed."""
    pattern = SOURCE_CONFIG[source]["file_pattern"]
    strays = []
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and not fnmatch.fnmatch(p.name, pattern):
            strays.append(p)
    return strays


def check_source(source: str, input_dir: Path | None) -> bool:
    """Checks one source's raw directory. Returns True if everything matches
    the manifest exactly (every expected year present with the expected file
    count, and no stray files), False otherwise."""
    cfg = SOURCE_CONFIG[source]
    input_dir = Path(input_dir) if input_dir is not None else cfg["default_dir"]

    print(f"\n=== {source} ({input_dir}) ===")
    if not input_dir.exists():
        print(f"  MISSING: directory does not exist.")
        logger.warning("%s: directory does not exist: %s", source, input_dir)
        return False

    ok = True

    try:
        by_year = find_files_by_year(source, input_dir)
    except FileNotFoundError:
        by_year = {}
        print(f"  No files matching '{cfg['file_pattern']}' found under {input_dir}.")
        ok = False

    expected_years = list(range(START_YEAR, END_YEAR + 1))
    missing_years = [y for y in expected_years if y not in by_year]
    if missing_years:
        ok = False
        print(f"  Missing years ({len(missing_years)} of {len(expected_years)}): "
              f"{missing_years}")
    else:
        print(f"  All {len(expected_years)} years ({START_YEAR}-{END_YEAR}) present.")

    count_issues = []
    for year in expected_years:
        if year not in by_year:
            continue
        actual = len(by_year[year])
        expected = expected_count(year)
        if actual != expected:
            count_issues.append((year, actual, expected))
    if count_issues:
        ok = False
        print(f"  Years with an unexpected file count ({len(count_issues)}):")
        for year, actual, expected in count_issues:
            label = "short" if actual < expected else "extra"
            print(f"    {year}: {actual} file(s), expected {expected} ({label})")
    elif by_year:
        print("  Every present year has the expected file count.")

    strays = find_stray_files(source, input_dir)
    if strays:
        print(f"  Stray files not matching '{cfg['file_pattern']}' ({len(strays)}), "
              f"ignored by the training script but worth a look:")
        for p in strays:
            print(f"    {p.relative_to(input_dir) if p.is_relative_to(input_dir) else p}")
    else:
        print("  No stray files.")

    return ok and not strays


def main():
    args = parse_args()
    sources = list(SOURCE_CONFIG.keys()) if args.source == "ALL" else [args.source]

    results = {}
    for source in sources:
        input_dir = args.input_dir if len(sources) == 1 else None
        results[source] = check_source(source, input_dir)

    print("\n=== Summary ===")
    for source, ok in results.items():
        print(f"  {source}: {'OK' if ok else 'ISSUES FOUND -- see above'}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
