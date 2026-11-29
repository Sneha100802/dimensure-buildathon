"""Generate reproducible DimenSure sample inputs and row-level ground truth."""

from pathlib import Path
from random import Random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from dimensure.config import RateCard, load_rate_card
from dimensure.schema import STANDARD_BILLING_SCHEMA, STANDARD_CATALOGUE_SCHEMA


SEED = 42
BILLING_ROWS = 500
DUPLICATES = 5
WRONG_DIVISOR = 4000
DIMENSIONS = ["length_cm", "width_cm", "height_cm"]
CARRIER_DIMENSIONS = [f"carrier_{name}" for name in DIMENSIONS]

PRODUCTS = [
    ("APP-01", "Cotton T-shirt", 28, 22, 2, 0.18),
    ("APP-02", "Denim jeans", 32, 25, 5, 0.62),
    ("APP-03", "Running shorts", 24, 19, 3, 0.19),
    ("APP-04", "Fleece sweatshirt", 35, 28, 7, 0.54),
    ("APP-05", "Cotton socks, 3 pairs", 20, 14, 4, 0.16),
    ("ELE-01", "USB-C cable", 12, 10, 3, 0.07),
    ("ELE-02", "Laptop stand", 31, 24, 5, 0.68),
    ("ELE-03", "Wireless mouse", 15, 10, 6, 0.14),
    ("ELE-04", "Power strip", 33, 10, 5, 0.43),
    ("ELE-05", "Tablet sleeve", 30, 23, 4, 0.21),
    ("KIT-01", "Silicone spatula", 29, 6, 2, 0.08),
    ("KIT-02", "Steel lunch box", 23, 17, 8, 0.46),
    ("KIT-03", "Bamboo chopping board", 37, 27, 4, 0.94),
    ("KIT-04", "Mixing bowl set", 29, 28, 15, 0.85),
    ("KIT-05", "French press", 23, 17, 13, 0.58),
    ("COS-01", "Lip balm duo", 9, 4, 3, 0.04),
    ("COS-02", "Face wash", 17, 7, 6, 0.19),
    ("COS-03", "Body lotion", 21, 9, 7, 0.33),
    ("COS-04", "Skincare gift set", 27, 20, 8, 0.51),
    ("COS-05", "Makeup brush set", 23, 13, 5, 0.20),
    ("BOK-01", "Paperback novel", 21, 14, 3, 0.31),
    ("BOK-02", "Hardcover cookbook", 29, 23, 4, 0.97),
    ("BOK-03", "Children's picture book", 27, 23, 2, 0.39),
    ("BOK-04", "Boxed trilogy", 24, 17, 12, 1.22),
    ("BOK-05", "Pocket guide", 16, 11, 2, 0.17),
]
CORRECTED_DIMENSIONS = {"APP-01": (32, 25, 6), "KIT-01": (33, 12, 8)}
OVERSIZED_BOXES = [(24, 18, 10), (29, 21, 12), (35, 24, 15)]
OVERSIZED_SKUS = ("ELE-01", "COS-01")


def slab_counts(
    dimensions: pd.DataFrame, actual_kg: pd.Series, divisor: float, slab_kg: float
) -> pd.Series:
    """Calculate the slabs implied by a set of dimensions and actual weights."""
    volumetric_kg = dimensions.prod(axis=1) / divisor
    chargeable_kg = pd.concat([actual_kg, volumetric_kg], axis=1).max(axis=1)
    return np.ceil(chargeable_kg / slab_kg).astype(int)


def generate_billing(
    catalogue: pd.DataFrame, rates: RateCard, rng: Random, *, month: str = "2026-10",
    id_offset: int = 0, divisor_errors: int = 20, rounding_errors: int = 10, duplicate_count: int = DUPLICATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create one month of billing with configurable error counts and ID ranges."""
    shipment_count = BILLING_ROWS - duplicate_count
    skus = catalogue["sku"].tolist()
    repeats, remainder = divmod(shipment_count, len(skus))
    shipment_skus = skus * repeats + rng.sample(skus, remainder)
    rng.shuffle(shipment_skus)

    period = pd.Period(month, freq="M")
    days = pd.date_range(period.start_time, periods=period.days_in_month)
    ids = range(id_offset + 1, id_offset + shipment_count + 1)
    billing = pd.DataFrame(
        {
            "awb": [f"AWB{number:09d}" for number in ids],
            "order_id": [f"ORD-{number:05d}" for number in ids],
            "sku": shipment_skus,
            "date": days.take(np.arange(shipment_count) * len(days) // shipment_count),
        }
    )
    products = catalogue.set_index("sku")
    actual_kg = billing["sku"].map(products["weight_kg"])
    declared_dimensions = billing.join(products[DIMENSIONS], on="sku")[DIMENSIONS]
    billing[CARRIER_DIMENSIONS] = declared_dimensions
    billing["true_cause"] = ""
    billing["sub_cause"] = ""
    billing["true_loss_rs"] = 0.0

    for sku, dimensions in CORRECTED_DIMENSIONS.items():
        rows = billing["sku"].eq(sku)
        billing.loc[rows, CARRIER_DIMENSIONS] = dimensions
        billing.loc[rows, "true_cause"] = "CATALOGUE_WRONG"

    for sku in OVERSIZED_SKUS:
        rows = billing["sku"].eq(sku)
        boxes = [
            OVERSIZED_BOXES[number % len(OVERSIZED_BOXES)] for number in range(int(rows.sum()))
        ]
        rng.shuffle(boxes)
        billing.loc[rows, CARRIER_DIMENSIONS] = np.array(boxes)
        billing.loc[rows, "true_cause"] = "OVERSIZED_BOX"

    declared = slab_counts(declared_dimensions, actual_kg, rates.volumetric_divisor, rates.slab_kg)
    carrier_dimensions = billing[CARRIER_DIMENSIONS]
    correct = slab_counts(carrier_dimensions, actual_kg, rates.volumetric_divisor, rates.slab_kg)
    wrong = slab_counts(carrier_dimensions, actual_kg, WRONG_DIVISOR, rates.slab_kg)
    charged = correct.copy()
    ordinary = billing["true_cause"].eq("")
    divisor_rows = rng.sample(billing.index[ordinary & wrong.gt(correct)].tolist(), divisor_errors)
    remaining = billing.index[ordinary].difference(divisor_rows).tolist()
    rounding_rows = rng.sample(remaining, rounding_errors)
    remaining = sorted(set(remaining) - set(rounding_rows))

    charged.loc[divisor_rows] = wrong.loc[divisor_rows]
    charged.loc[rounding_rows] += 1
    billing.loc[divisor_rows + rounding_rows, "true_cause"] = "CARRIER_ERROR"
    billing.loc[divisor_rows, "sub_cause"] = "WRONG_DIVISOR"
    billing.loc[rounding_rows, "sub_cause"] = "SLAB_ROUNDING"
    billing["charged_weight_kg"] = charged * rates.slab_kg
    billing["charged_amount"] = (charged * rates.rate_per_slab).round(2)

    preventable = billing["true_cause"].isin(["CATALOGUE_WRONG", "OVERSIZED_BOX"])
    expected = correct.where(~preventable, declared)
    billing["true_loss_rs"] = (
        billing["charged_amount"] - (expected * rates.rate_per_slab).round(2)
    ).round(2)

    duplicates = billing.loc[rng.sample(remaining, duplicate_count)].copy()
    duplicates["true_cause"] = "DUPLICATE"
    duplicates["true_loss_rs"] = duplicates["charged_amount"]
    billing = pd.concat([billing, duplicates]).sort_values("date", kind="stable").reset_index(drop=True)
    billing["billing_row"] = billing.index + 1
    planted = billing.loc[
        billing["true_cause"].ne(""),
        ["billing_row", "awb", "order_id", "sku", "true_cause", "sub_cause", "true_loss_rs"],
    ]
    return billing[list(STANDARD_BILLING_SCHEMA)], planted


def alternate_format(billing: pd.DataFrame) -> pd.DataFrame:
    """Rename and reformat billing fields while preserving their underlying values."""
    alternate = billing.rename(
        columns={
            "awb": "Docket No",
            "order_id": "Order Ref",
            "sku": "Item Code",
            "date": "Ship Date",
            "charged_weight_kg": "Charged Wt (kg)",
            "charged_amount": "Freight",
            "carrier_length_cm": "Box L (cm)",
            "carrier_width_cm": "Box W (cm)",
            "carrier_height_cm": "Box H (cm)",
        }
    )
    variants = billing.index % 3
    alternate["Docket No"] = alternate["Docket No"].mask(variants == 0, " " + alternate["Docket No"] + " ")
    iso_dates = billing["date"].dt.strftime("%Y-%m-%d")
    alternate["Ship Date"] = iso_dates.mask(variants == 1, billing["date"].dt.strftime("%d %b %Y"))
    alternate["Charged Wt (kg)"] = [
        f"{value:.2f} kg" if variant == 1 else f"{value:g}"
        for value, variant in zip(billing["charged_weight_kg"], variants)
    ]
    alternate["Freight"] = [
        f"Rs. {value:,.2f}" if variant == 2 else f"{value:.2f}"
        for value, variant in zip(billing["charged_amount"], variants)
    ]
    return alternate


def second_alternate_format(billing: pd.DataFrame) -> pd.DataFrame:
    """Express the same rows with grams and a single length × width × height field."""
    return pd.DataFrame({
        "Consignment No": billing["awb"],
        "Dispatch Date": billing["date"].dt.strftime("%Y-%m-%d"),
        "Product Code": billing["sku"],
        "Shipping Fee": billing["charged_amount"],
        "LxWxH": billing["carrier_length_cm"].astype(str) + "x"
        + billing["carrier_width_cm"].astype(str) + "x" + billing["carrier_height_cm"].astype(str),
        "Billed Weight (g)": billing["charged_weight_kg"].mul(1000).round().astype(int),
        "Order Number": billing["order_id"],
    })


def main() -> None:
    """Write the fixture files and print a summary of the planted errors."""
    rates = load_rate_card(ROOT / "config" / "rate_card.yaml")
    catalogue = pd.DataFrame(PRODUCTS, columns=list(STANDARD_CATALOGUE_SCHEMA))
    billing, planted = generate_billing(catalogue, rates, Random(SEED))
    output = ROOT / "data"
    output.mkdir(exist_ok=True)
    catalogue.to_csv(output / "catalogue.csv", index=False)
    billing.to_csv(output / "billing.csv", index=False)
    planted.to_csv(output / "ground_truth.csv", index=False)
    alternate_format(billing).to_csv(output / "billing_alt_format.csv", index=False)
    second_alternate_format(billing).to_csv(output / "billing_alt_format_2.csv", index=False)

    print(f"Generated {len(catalogue)} SKUs and {len(billing)} billing rows.")
    for (cause, sub_cause), group in planted.groupby(["true_cause", "sub_cause"], sort=True):
        label = f"{cause} ({sub_cause})" if sub_cause else cause
        print(f"{label}: {len(group)} rows, Rs. {group['true_loss_rs'].sum():,.2f}")
    print(f"Total planted: {len(planted)} rows, Rs. {planted['true_loss_rs'].sum():,.2f}")


if __name__ == "__main__":
    main()
