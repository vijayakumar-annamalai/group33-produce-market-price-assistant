"""Tests for dialogue manager multi-turn behaviour."""

import pytest

from src.dialogue_manager import DialogueManager
from src.schemas import DialogueState, NLUResult


@pytest.fixture
def manager():
    return DialogueManager()


def test_complete_enquiry_returns_query(manager):
    state = DialogueState()
    decision = manager.update(
        NLUResult(
            intent="get_price",
            crop="tomato",
            grade="A",
            markets=["Pune"],
        ),
        state,
    )
    assert decision.action == "query"
    assert decision.state.crop == "tomato"
    assert decision.state.grade == "A"
    assert decision.state.markets == ["Pune"]
    assert decision.message is None


@pytest.mark.parametrize(
    "nlu",
    [
        NLUResult(intent="get_price", grade="A", markets=["Pune"]),
        NLUResult(intent="get_price", crop="tomato", markets=["Pune"]),
        NLUResult(intent="get_price", crop="tomato", grade="A"),
    ],
    ids=["missing_crop", "missing_grade", "missing_market"],
)
def test_missing_slot_clarifies(manager, nlu):
    decision = manager.update(nlu, DialogueState())
    assert decision.action == "clarify"
    assert decision.message


def test_follow_up_market_retains_crop_and_grade(manager):
    state = DialogueState()
    state = manager.update(
        NLUResult(
            intent="get_price",
            crop="tomato",
            grade="A",
            markets=["Pune"],
        ),
        state,
    ).state

    decision = manager.update(
        NLUResult(intent="unknown", markets=["Mumbai"]),
        state,
    )

    assert decision.action == "query"
    assert decision.state.crop == "tomato"
    assert decision.state.grade == "A"
    assert decision.state.markets == ["Mumbai"]


def test_correction_replaces_specified_values_only(manager):
    state = manager.update(
        NLUResult(
            intent="get_price",
            crop="tomato",
            grade="A",
            markets=["Mumbai"],
        ),
        DialogueState(),
    ).state

    decision = manager.update(
        NLUResult(
            intent="get_price",
            crop="onions",
            grade="B",
            is_correction=True,
        ),
        state,
    )

    assert decision.action == "query"
    assert decision.state.crop == "onion"
    assert decision.state.grade == "B"
    assert decision.state.markets == ["Mumbai"]


def test_comparison_preserves_both_markets(manager):
    decision = manager.update(
        NLUResult(
            intent="compare_prices",
            crop="tomato",
            grade="A",
            markets=["Pune", "Nashik"],
        ),
        DialogueState(),
    )
    assert decision.action == "query"
    assert decision.state.markets == ["Pune", "Nashik"]
    assert decision.state.intent == "compare_prices"


def test_comparison_with_one_market_clarifies(manager):
    decision = manager.update(
        NLUResult(
            intent="compare_prices",
            crop="tomato",
            grade="A",
            markets=["Pune"],
        ),
        DialogueState(),
    )
    assert decision.action == "clarify"
    assert decision.message and "market" in decision.message.lower()


def test_out_of_scope_rejects_without_corrupting_state(manager):
    state = DialogueState(
        intent="get_price",
        crop="tomato",
        grade="A",
        markets=["Pune"],
    )
    before = DialogueState(
        intent=state.intent,
        crop=state.crop,
        grade=state.grade,
        markets=list(state.markets),
        date=state.date,
        unit=state.unit,
    )

    decision = manager.update(NLUResult(intent="out_of_scope"), state)

    assert decision.action == "reject"
    assert decision.state == before
    assert state == before


def test_independent_sessions_no_shared_mutation(manager):
    session_a = DialogueState()
    session_b = DialogueState()

    manager.update(
        NLUResult(
            intent="get_price",
            crop="tomato",
            grade="A",
            markets=["Pune"],
        ),
        session_a,
    )
    manager.update(
        NLUResult(
            intent="get_price",
            crop="onion",
            grade="B",
            markets=["Mumbai"],
        ),
        session_b,
    )

    assert session_a.crop is None
    assert session_a.markets == []
    assert session_b.crop is None
    assert session_b.markets == []


def test_clarification_answer_completes_pending_request(manager):
    state = DialogueState()
    pending = manager.update(
        NLUResult(intent="get_price", grade="B", markets=["Nashik"]),
        state,
    )
    assert pending.action == "clarify"
    state = pending.state

    decision = manager.update(
        NLUResult(intent="get_price", crop="onion"),
        state,
    )
    assert decision.action == "query"
    assert decision.state.crop == "onion"
    assert decision.state.grade == "B"
    assert decision.state.markets == ["Nashik"]