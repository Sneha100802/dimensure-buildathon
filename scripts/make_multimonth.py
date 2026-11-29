"""Generate separate August–October sample files with varied billing error rates."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
import sys

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dimensure.config import RateCard, load_rate_card
from dimensure.schema import STANDARD_CATALOGUE_SCHEMA
from scripts.make_data import BILLING_ROWS, PRODUCTS, ROOT, SEED, generate_billing


# Month, wrong-divisor charges, extra-slab charges, and duplicate charges.
MONTHS = (
    ("2026-08", 10, 4, 2),
    ("2026-09", 20, 10, 5),
    ("2026-10", 30, 15, 8),
)


def generate_multimonth(rates: RateCard) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the shared catalogue, combined billing, and globally indexed ground truth."""
    catalogue = pd.DataFrame(PRODUCTS, columns=list(STANDARD_CATALOGUE_SCHEMA))
    rng = Random(SEED)
    billing_frames, truth_frames = [], []
    for index, (month, divisor, rounding, duplicates) in enumerate(MONTHS):
        offset = index * BILLING_ROWS
        billing, truth = generate_billing(
            catalogue, rates, rng, month=month, id_offset=offset,
            divisor_errors=divisor, rounding_errors=rounding, duplicate_count=duplicates,
        )
        billing_frames.append(billing)
        truth_frames.append(truth.assign(billing_row=truth["billing_row"] + offset))
    return catalogue, pd.concat(billing_frames, ignore_index=True), pd.concat(truth_frames, ignore_index=True)


def main() -> None:
    """Write fixture CSVs to a directory separate from the single-month sample."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "multimonth")
    output = parser.parse_args().output_dir
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    catalogue, billing, truth = generate_multimonth(rates)
    output.mkdir(parents=True, exist_ok=True)
    catalogue.to_csv(output / "catalogue.csv", index=False)
    billing.to_csv(output / "billing.csv", index=False)
    truth.to_csv(output / "ground_truth.csv", index=False)
    print(f"Wrote {len(catalogue)} SKUs, {len(billing)} billing rows, and {len(truth)} planted findings to {output}.")


if __name__ == "__main__":
    main()
