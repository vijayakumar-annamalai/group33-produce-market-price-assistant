"""Grounded response generation for AgriPrice AI.
Owner: VISHAL SINGH TOMAR
Formats retrieved PriceRecord objects only. It never invents, estimates or
re-derives prices from anything other than the records it is given, and it
never compares records that differ in crop, grade, date or currency.
"""
from __future__ import annotations

from collections import OrderedDict

from src.schemas import DialogueState, PriceRecord

DISCLAIMER = (
    "Note: all prices shown are synthetic (simulated) data for demonstration "
    "only, not real market prices."
)

# Multiples of one kg. The Price Engine normalizes prices into the requested
# unit; these factors are only a fallback for records normalized per kg.
UNIT_FACTORS = {"kg": 1.0, "quintal": 100.0, "tonne": 1000.0}
CURRENCY_SYMBOLS = {"INR": "₹"}

UNSUPPORTED_MESSAGE = (
    "I can only help with produce market prices, for example the price of a "
    "crop in a market, or a comparison between markets."
)


def _money(value: float, currency: str) -> str:
    symbol = CURRENCY_SYMBOLS.get(currency)
    number = f"{value:,.2f}"
    return f"{symbol}{number}" if symbol else f"{currency} {number}"


def _display_price(rec: PriceRecord, unit: str) -> tuple[float, str]:
    """Return the price in the requested unit, when available."""

    # Preserve the original recorded price when units already match.
    if rec.unit == unit:
        return rec.price, rec.unit

    # Price Engine already converted the record to the requested unit.
    if rec.normalized_unit == unit:
        return rec.normalized_price, unit

    # Compatibility with mock records normalized per kg.
    factor = UNIT_FACTORS.get(unit)
    if factor is not None and rec.normalized_unit == "kg":
        return rec.normalized_price * factor, unit

    # Safe fallback when conversion information is unavailable.
    return rec.price, rec.unit


def _record_line(rec: PriceRecord, unit: str) -> str:
    price, shown_unit = _display_price(rec, unit)
    line = f"- {rec.market}: {_money(price, rec.currency)} per {shown_unit}"
    if rec.unit != shown_unit:
        line += f" (listed as {_money(rec.price, rec.currency)} per {rec.unit})"
    return line


def _group_header(rec: PriceRecord) -> str:
    return f"{rec.crop.title()}, Grade {rec.grade}, {rec.date}"


def _request_summary(state: DialogueState) -> str:
    parts = []
    if state.crop:
        parts.append(state.crop)
    if state.grade:
        parts.append(f"Grade {state.grade}")
    if state.markets:
        parts.append("in " + ", ".join(state.markets))
    if state.date:
        parts.append(f"on {state.date}")
    return " ".join(parts) if parts else "your request"


def _comparison_lines(group: list[PriceRecord], unit: str) -> list[str]:
    """Comparison for records already known to share crop, grade, date, currency."""
    if len(group) < 2:
        return []
    if len({r.normalized_unit for r in group}) != 1:
        return ["Prices use different normalized units, so I have not compared them."]
    ordered = sorted(group, key=lambda r: r.normalized_price)
    low, high = ordered[0], ordered[-1]
    low_price, shown_unit = _display_price(low, unit)
    high_price, _ = _display_price(high, unit)
    if low.normalized_price == high.normalized_price:
        return [f"Comparison: all {len(group)} markets have the same price."]
    diff = high_price - low_price
    return [
        f"Comparison: lowest is {low.market} at {_money(low_price, low.currency)} "
        f"per {shown_unit}; highest is {high.market} at "
        f"{_money(high_price, high.currency)} per {shown_unit}; "
        f"difference {_money(diff, low.currency)} per {shown_unit}."
    ]


def _body(state: DialogueState, records: list[PriceRecord]) -> str:
    if not records:
        return (
            f"No price data is available for {_request_summary(state)}. "
            "Try a different date, grade or market."
        )

    groups: "OrderedDict[tuple, list[PriceRecord]]" = OrderedDict()
    for rec in records:
        key = (rec.crop, rec.grade, rec.date, rec.currency)
        groups.setdefault(key, []).append(rec)

    lines: list[str] = []
    for group in groups.values():
        lines.append(_group_header(group[0]) + ":")
        lines.extend(_record_line(r, state.unit) for r in group)
        lines.extend(_comparison_lines(group, state.unit))
        lines.append("")

    if len(groups) > 1:
        lines.append(
            "These records differ in crop, grade or date, so they are shown "
            "separately and not compared."
        )

    returned = {r.market.lower() for r in records}
    missing = [m for m in state.markets if m.lower() not in returned]
    if missing:
        lines.append(f"No data found for: {', '.join(missing)}.")

    return "\n".join(lines).strip()


def generate_response(state: DialogueState, records: list[PriceRecord]) -> str:
    """Build the user-facing reply for a 'query' decision.

    Clarification and rejection messages are shown by the caller directly from
    DialogueDecision.message and do not pass through here.
    """
    if state.intent in ("unknown", "out_of_scope") and not records:
        body = UNSUPPORTED_MESSAGE
    else:
        body = _body(state, records)
    return f"{body}\n\n{DISCLAIMER}"