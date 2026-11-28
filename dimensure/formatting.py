"""Display money and weight consistently in claims."""

import re


def format_rupees(value: float) -> str:
    """Format a rupee value with paise and Indian digit grouping."""
    whole, paise = f"{abs(value):.2f}".split(".")
    grouped = re.sub(r"(?<=\d)(?=(?:\d{2})*\d{3}$)", ",", whole)
    sign = "-" if value < 0 else ""
    return f"Rs. {sign}{grouped}.{paise}"


def format_weight(value: float | None) -> str:
    """Format a weight in kilograms or mark a missing measurement."""
    return f"{value:.6f}".rstrip("0").rstrip(".") + " kg" if value is not None else "Unavailable"
