from src.schemas import DialogueState, NLUResult


def test_default_state():
    state = DialogueState()
    assert state.crop is None
    assert state.unit == "kg"


def test_independent_session_state():
    first = DialogueState()
    second = DialogueState()

    first.markets.append("Pune")

    assert second.markets == []


def test_nlu_default():
    result = NLUResult()
    assert result.intent == "unknown"
    assert result.is_correction is False
