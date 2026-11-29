"""Display money and weight consistently in claims."""

import re
from collections.abc import Iterable
from decimal import Decimal


DUPLICATE_CHARGE_NOTE = "Duplicate charge. This AWB was already billed once."
RATE_BASIS = "Illustrative rate assumptions"


def describe_divisor(lower: float, upper: float | None, configured: float) -> str:
    """State what the rounded charge implies about the divisor in the audit rate card."""
    def display(value: float) -> str:
        return f"{value:,.2f}".rstrip("0").rstrip(".")

    audit_rate = f"The audit rate card uses {display(configured)}."
    if upper is not None and upper <= configured:
        return f"It was billed as if the volumetric divisor were about {display(upper)} or lower. {audit_rate}"
    if upper is None:
        return f"The billed weight fits a volumetric divisor of about {display(lower)} or higher. {audit_rate}"
    return (f"The billed weight fits a volumetric divisor from about {display(lower)} "
            f"to just under {display(upper)}. {audit_rate}")


def format_rupees(value: float | Decimal) -> str:
    """Format a rupee value with paise and Indian digit grouping."""
    whole, paise = f"{abs(value):.2f}".split(".")
    grouped = re.sub(r"(?<=\d)(?=(?:\d{2})*\d{3}$)", ",", whole)
    sign = "-" if value < 0 else ""
    return f"Rs. {sign}{grouped}.{paise}"


def format_weight(value: float | None) -> str:
    """Format a weight in kilograms or mark a missing measurement."""
    return f"{value:.6f}".rstrip("0").rstrip(".") + " kg" if value is not None else "Unavailable"


def format_dimensions(dimensions: Iterable[float | None]) -> str:
    """Format length, width and height in centimetres."""
    return " × ".join(f"{value:.2f}".rstrip("0").rstrip(".") if value is not None else "—"
                      for value in dimensions) + " cm"
