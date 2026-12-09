"""MOCK NLU, dialogue manager and price engine for UI development.

These are stand-ins with sample records, NOT production modules and NOT live
integration. Used by tests/test_integration.py and `python app.py --mock`.
"""
from __future__ import annotations

import copy
import re

from src.schemas import DialogueDecision, DialogueState, NLUResult, PriceRecord


def _rec(crop, grade, market, price, unit, date="2026-12-05"):
    factor = {"kg": 1, "quintal": 100, "tonne": 1000}[unit]
    return PriceRecord(crop=crop, grade=grade, market=market, price=price,
                       unit=unit, date=date, normalized_price=price / factor)


SAMPLE_RECORDS = [
    _rec("tomato", "A", "Pune", 3500.0, "quintal"),
    _rec("tomato", "A", "Nashik", 3200.0, "quintal"),
    _rec("tomato", "A", "Mumbai", 3800.0, "quintal"),
    _rec("tomato", "B", "Pune", 2800.0, "quintal"),
    _rec("onion", "B", "Pune", 2200.0, "quintal"),
    _rec("onion", "B", "Nashik", 2000.0, "quintal"),
    _rec("onion", "B", "Mumbai", 24.0, "kg"),
    _rec("onion", "A", "Pune", 2600.0, "quintal"),
]

CROPS = ["tomato", "onion"]
MARKETS = ["Pune", "Nashik", "Mumbai"]
OUT_OF_SCOPE_WORDS = ("weather", "news", "stock", "cricket")


def mock_nlu(text: str, state: DialogueState | None = None) -> NLUResult:
    low = text.lower()
    result = NLUResult()
    result.crop = next((c for c in CROPS if c in low), None)
    grade = re.search(r"grade\s*([abc])\b", low)
    result.grade = grade.group(1).upper() if grade else None
    result.markets = [m for m in MARKETS if m.lower() in low]
    date = re.search(r"\d{4}-\d{2}-\d{2}", low)
    result.date = date.group(0) if date else None
    for unit in ("quintal", "tonne", "kg"):
        if unit in low:
            result.unit = unit
            break
    result.is_correction = low.startswith(("actually", "no,", "i meant"))
    if any(w in low for w in OUT_OF_SCOPE_WORDS):
        result.intent = "out_of_scope"
    elif "compare" in low:
        result.intent = "compare_prices"
    elif result.crop or result.grade or result.markets:
        result.intent = "get_price"
    return result


def mock_dialogue(nlu: NLUResult, state: DialogueState) -> DialogueDecision:
    """Mirrors the wording and priority order of the real DialogueManager."""
    if nlu.intent == "out_of_scope":
        return DialogueDecision(
            "reject", copy.deepcopy(state),
            "I can help with produce market prices and comparisons. "
            "Please ask about crop prices in supported markets.")
    if nlu.intent == "unknown":
        return DialogueDecision(
            "reject", copy.deepcopy(state),
            "I could not understand that as a price enquiry.")
    new = copy.deepcopy(state)
    new.intent = nlu.intent
    for name in ("crop", "grade", "date"):
        value = getattr(nlu, name)
        if value is not None:
            setattr(new, name, value)
    if nlu.markets:
        new.markets = list(nlu.markets)
    if nlu.unit:
        new.unit = nlu.unit
    if new.crop is None:
        return DialogueDecision("clarify", new, "Which crop would you like prices for?")
    if new.grade is None:
        return DialogueDecision("clarify", new, "Which grade should I use: A, B, or C?")
    if not new.markets:
        msg = ("Which markets should I compare? Please name at least two."
               if new.intent == "compare_prices" else "Which market should I check?")
        return DialogueDecision("clarify", new, msg)
    if new.intent == "compare_prices" and len(new.markets) < 2:
        return DialogueDecision("clarify", new, "Which other market should I compare with?")
    return DialogueDecision("query", new)


def mock_price_lookup(state: DialogueState) -> list[PriceRecord]:
    found = [r for r in SAMPLE_RECORDS
             if r.crop == state.crop and r.grade == state.grade
             and r.market in state.markets
             and (state.date is None or r.date == state.date)]
    return found
