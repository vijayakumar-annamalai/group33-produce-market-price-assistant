"""MOCKED integration tests for the UI orchestration (app.py).

NLU, dialogue manager and price engine are mocks from tests/mock_pipeline.py.
These are NOT live integration tests.
"""
import json

import pytest

from app import INVALID_REQUEST, SAFE_ERROR, ChatSession, Pipeline, build_mock_pipeline
from src.response_generator import DISCLAIMER
from src.schemas import DialogueState


@pytest.fixture
def session():
    return ChatSession(build_mock_pipeline())


def test_full_enquiry(session):
    out = session.handle("What is the price of Grade A tomato in Pune?")
    assert "Pune" in out and "₹35.00 per kg" in out
    assert DISCLAIMER in out


def test_compare_markets(session):
    out = session.handle("Compare Grade A tomato prices in Pune and Nashik")
    assert "lowest is Nashik" in out and "highest is Pune" in out


def test_multi_turn_context_retained(session):
    session.handle("What is the price of Grade A tomato in Pune?")
    out = session.handle("What about Mumbai?")
    assert "Tomato, Grade A" in out and "Mumbai" in out and "₹38.00" in out
    assert session.state.crop == "tomato" and session.state.grade == "A"


def test_clarification_displayed_directly(session):
    out = session.handle("Tomato price")
    assert out == "Which grade should I use: A, B, or C?"


def test_correction_to_grade_b_onion(session):
    session.handle("What is the price of Grade A tomato in Pune?")
    out = session.handle("Actually, Grade B onion in Pune")
    assert "Onion, Grade B" in out and "₹22.00 per kg" in out


def test_unsupported_input_safe(session):
    out = session.handle("What is the weather today?")
    assert "I can help with produce market prices" in out
    assert "Traceback" not in out


def test_empty_input(session):
    assert "Please type" in session.handle("   ")
    assert session.history == []


def test_reset_clears_state(session):
    session.handle("Grade A tomato in Pune")
    session.reset()
    assert session.state == DialogueState()
    assert session.history == [] and session.messages() == []
    # context really gone: follow-up now needs clarification
    assert session.handle("What about Mumbai?") == "Which crop would you like prices for?"


def test_sessions_are_independent():
    pipeline = build_mock_pipeline()
    a, b = ChatSession(pipeline), ChatSession(pipeline)
    a.handle("Grade A tomato in Pune")
    assert b.state == DialogueState()


def test_pipeline_error_is_safe():
    base = build_mock_pipeline()

    def boom(state):
        raise RuntimeError("secret internal detail")

    s = ChatSession(Pipeline(base.nlu, base.dialogue, boom))
    out = s.handle("Grade A tomato in Pune")
    assert out == SAFE_ERROR and "secret" not in out


def test_empty_price_result_is_explicit(session):
    out = session.handle("Grade C tomato in Pune")
    assert "No price data is available" in out


def test_messages_format_and_transcript(session, tmp_path):
    session.handle("Grade A tomato in Pune")
    msgs = session.messages()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    path = tmp_path / "t.json"
    session.save_transcript(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["turns"]) == 1


def test_invalid_query_gets_clear_message():
    base = build_mock_pipeline()

    def reject(state):
        raise ValueError("Unit must be a string.")

    s = ChatSession(Pipeline(base.nlu, base.dialogue, reject))
    out = s.handle("Grade A tomato in Pune")
    assert out == INVALID_REQUEST and "Unit must" not in out
