"""Build data/splits.json and results/splits_summary.json from the prompt and answer tables."""

import argparse
import json
from pathlib import Path

from krillion import splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=splits.ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=splits.ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(splits.make_splits(args.data_dir, args.results_dir), indent=1))


if __name__ == "__main__":
    main()
