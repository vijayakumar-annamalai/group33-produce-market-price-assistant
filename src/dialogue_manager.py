"""Dialogue management and conversation memory.

Owner: SUKRIT SARKAR
Responsibilities:
- Maintain conversational context.
- Handle follow-ups and corrections.
- Request missing information.
"""

from __future__ import annotations

import re
from config import DEFAULT_UNIT
from src.schemas import (
    NLUResult,
    DialogueState,
    DialogueDecision,
)

_PRICE_INTENTS = frozenset({"get_price", "compare_prices"})

_MARKET_ALIASES: dict[str, str] = {
    "pune": "Pune",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "nashik": "Nashik",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "hyderabad": "Hyderabad",
    "ahmedabad": "Ahmedabad",
}

_VALID_GRADES = frozenset({"A", "B", "C"})
_VALID_UNITS = frozenset({"kg", "quintal", "tonne"})
_UNIT_ALIASES: dict[str, str] = {
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "qtl": "quintal",
    "quintals": "quintal",
    "ton": "tonne",
    "tons": "tonne",
    "tonnes": "tonne",
}

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _copy_state(state: DialogueState) -> DialogueState:
    return DialogueState(
        intent=state.intent,
        crop=state.crop,
        grade=state.grade,
        markets=list(state.markets),
        date=state.date,
        unit=state.unit,
    )


def _normalize_crop(crop: str) -> str:
    text = crop.strip().lower()
    if text.endswith("ies"):
        text = text[:-3] + "y"
    elif text.endswith("oes"):
        text = text[:-2]
    elif text.endswith("es") and len(text) > 3:
        text = text[:-2]
    elif text.endswith("s") and not text.endswith("ss"):
        text = text[:-1]
    return text


def _normalize_grade(grade: str) -> str | None:
    token = grade.strip().upper()
    if token in _VALID_GRADES:
        return token
    match = re.search(r"\b([ABC])\b", token)
    if match:
        return match.group(1)
    return None


def _normalize_market(market: str) -> str:
    key = " ".join(market.strip().lower().split())
    if key in _MARKET_ALIASES:
        return _MARKET_ALIASES[key]
    return " ".join(part.capitalize() for part in key.split())


def _normalize_unit(unit: str) -> str | None:
    key = unit.strip().lower()
    key = _UNIT_ALIASES.get(key, key)
    return key if key in _VALID_UNITS else None


def _normalize_date(date: str) -> str | None:
    text = date.strip()
    return text if _ISO_DATE.match(text) else None


class DialogueManager:
    def update(
        self,
        result: NLUResult,
        state: DialogueState,
    ) -> DialogueDecision:
        if result.intent == "out_of_scope":
            return DialogueDecision(
                action="reject",
                state=_copy_state(state),
                message=(
                    "I can help with produce market prices and comparisons. "
                    "Please ask about crop prices in supported markets."
                ),
            )

        merged = _copy_state(state)
        intent = result.intent
        has_entity_update = _nlu_supplies_entities(result)
        if intent not in _PRICE_INTENTS and merged.intent in _PRICE_INTENTS:
            intent = merged.intent
        elif intent == "unknown" and not has_entity_update:
            return DialogueDecision(
                action="reject",
                state=_copy_state(state),
                message="I could not understand that as a price enquiry.",
            )
        elif intent not in _PRICE_INTENTS:
            return DialogueDecision(
                action="reject",
                state=_copy_state(state),
                message="I could not understand that as a price enquiry.",
            )
        merged.intent = intent

        if result.is_correction:
            _apply_correction(merged, result)
        else:
            _apply_follow_up(merged, result)

        _normalize_merged_state(merged)

        missing = _missing_requirements(merged)
        if missing:
            return DialogueDecision(
                action="clarify",
                state=merged,
                message=_clarification_message(missing, merged.intent),
            )

        return DialogueDecision(
            action="query",
            state=merged,
            message=None,
        )


def _nlu_supplies_entities(result: NLUResult) -> bool:
    return any(
        (
            result.crop is not None,
            result.grade is not None,
            result.date is not None,
            result.unit is not None,
            bool(result.markets),
        )
    )


def _apply_correction(state: DialogueState, result: NLUResult) -> None:
    if result.crop is not None:
        state.crop = result.crop
    if result.grade is not None:
        state.grade = result.grade
    if result.date is not None:
        state.date = result.date
    if result.unit is not None:
        state.unit = result.unit
    if result.markets:
        state.markets = list(result.markets)


def _apply_follow_up(state: DialogueState, result: NLUResult) -> None:
    if result.crop is not None:
        state.crop = result.crop
    if result.grade is not None:
        state.grade = result.grade
    if result.date is not None:
        state.date = result.date
    if result.unit is not None:
        state.unit = result.unit
    if not result.markets:
        return
    new_markets = list(result.markets)
    if state.intent == "compare_prices":
        for market in new_markets:
            if market not in state.markets:
                state.markets.append(market)
    else:
        state.markets = new_markets


def _normalize_merged_state(state: DialogueState) -> None:
    if state.crop is not None:
        state.crop = _normalize_crop(state.crop)
    if state.grade is not None:
        normalized = _normalize_grade(state.grade)
        state.grade = normalized if normalized else state.grade
    state.markets = [_normalize_market(m) for m in state.markets]
    # Preserve order while removing duplicates after normalization.
    seen: set[str] = set()
    unique: list[str] = []
    for market in state.markets:
        if market not in seen:
            seen.add(market)
            unique.append(market)
    state.markets = unique
    if state.date is not None:
        normalized_date = _normalize_date(state.date)
        state.date = normalized_date
    if state.unit:
        normalized_unit = _normalize_unit(state.unit)
        state.unit = normalized_unit or DEFAULT_UNIT
    elif not state.unit:
        state.unit = DEFAULT_UNIT


def _missing_requirements(state: DialogueState) -> list[str]:
    missing: list[str] = []
    if not state.crop:
        missing.append("crop")
    if not state.grade:
        missing.append("grade")
    if not state.markets:
        missing.append("market")
    elif state.intent == "compare_prices" and len(state.markets) < 2:
        missing.append("second_market")
    if state.grade and state.grade not in _VALID_GRADES:
        if "grade" not in missing:
            missing.append("grade")
    return missing


def _clarification_message(missing: list[str], intent: str) -> str:
    if "crop" in missing:
        return "Which crop would you like prices for?"
    if "grade" in missing:
        return "Which grade should I use: A, B, or C?"
    if "second_market" in missing:
        return "Which other market should I compare with?"
    if "market" in missing:
        if intent == "compare_prices":
            return "Which markets should I compare? Please name at least two."
        return "Which market should I check?"
    return "Please provide the missing details for your price request."