import json

import pytest

from src.nlu import NLU
from src.schemas import DialogueState, NLUResult


@pytest.fixture
def nlu():
    instance = NLU.__new__(NLU)
    return instance


def mock_response(nlu, payload):
    nlu._generate = lambda messages: json.dumps(payload)


def valid_payload(**overrides):
    payload = {
        "intent": "get_price",
        "crop": "tomatoes",
        "grade": None,
        "markets": ["Pune"],
        "date": None,
        "unit": None,
        "is_correction": False,
    }
    payload.update(overrides)
    return payload


# 1. Empty message
def test_empty_message_returns_default_result(nlu):
    result = nlu.parse("")
    assert isinstance(result, NLUResult)
    assert result.intent == "unknown"
    assert result.crop is None


# 2. Whitespace message
def test_whitespace_message_returns_default_result(nlu):
    result = nlu.parse(" ")
    assert result.intent == "unknown"


# 3. Invalid input type
def test_non_string_message_returns_default_result(nlu):
    result = nlu.parse(None)
    assert result.intent == "unknown"


# 4. Crop normalization
def test_normalize_crop_plural(nlu):
    assert nlu._normalize_crop("Tomatoes") == "tomato"


# 5. Unknown crop preservation
def test_normalize_unknown_crop(nlu):
    assert nlu._normalize_crop("Carrot") == "carrot"


# 6. Grade normalization
def test_normalize_grade(nlu):
    assert nlu._normalize_grade("Grade A") == "A"


# 7. Invalid grade
def test_invalid_grade_returns_none(nlu):
    assert nlu._normalize_grade("Grade D") is None


# 8. Market normalization
def test_normalize_market(nlu):
    assert nlu._normalize_market(" pune market ") == "Pune Market"


# 9. Unit normalization
def test_normalize_unit(nlu):
    assert nlu._normalize_unit("kilograms") == "kg"


# 10. Date normalization
def test_normalize_date(nlu):
    assert nlu._normalize_date("15-03-2026") == "2026-03-15"


# 11. Invalid date
def test_invalid_date_returns_none(nlu):
    assert nlu._normalize_date("not-a-date") is None


# 12. Valid JSON extraction
def test_extract_json(nlu):
    result = nlu._extract_json(
        'Some text {"intent":"get_price"} more text'
    )
    assert result == {"intent": "get_price"}


# 13. Malformed JSON
def test_malformed_json_returns_none(nlu):
    assert nlu._extract_json('{"intent":') is None


# 14. Complete price enquiry
def test_complete_price_enquiry(nlu):
    mock_response(nlu, valid_payload())

    result = nlu.parse("What is the price of tomatoes in Pune?")

    assert result.intent == "get_price"
    assert result.crop == "tomato"
    assert result.markets == ["Pune"]


# 15. Market comparison
def test_market_comparison(nlu):
    mock_response(
        nlu,
        valid_payload(
            intent="compare_prices",
            crop="tomato",
            grade="Grade A",
            markets=["Pune", "Nashik"],
        ),
    )

    result = nlu.parse(
        "Compare Grade A tomato prices in Pune and Nashik."
    )

    assert result.intent == "compare_prices"
    assert result.grade == "A"
    assert result.markets == ["Pune", "Nashik"]


# 16. Follow-up extracts only the new market
def test_followup_market_does_not_copy_previous_entities(nlu):
    mock_response(
        nlu,
        valid_payload(
            intent="get_price",
            crop=None,
            grade=None,
            markets=["Mumbai"],
        ),
    )

    previous_state = DialogueState(
        crop="tomato",
        grade="A",
        markets=["Pune", "Nashik"],
    )

    result = nlu.parse("What about Mumbai?", previous_state)

    assert result.markets == ["Mumbai"]
    assert result.crop is None
    assert result.grade is None


# 17. Correction with previous context
def test_correction_request(nlu):
    mock_response(
        nlu,
        valid_payload(
            crop="onions",
            grade="Grade B",
            markets=[],
            is_correction=True,
        ),
    )

    previous_state = DialogueState(
        crop="onion",
        grade="A",
        markets=["Pune"],
    )

    result = nlu.parse(
        "Actually Grade B onions.",
        previous_state,
    )

    assert result.crop == "onion"
    assert result.grade == "B"
    assert result.is_correction is True


# 18. Correction without previous context
def test_correction_without_previous_context_is_false(nlu):
    mock_response(
        nlu,
        valid_payload(is_correction=True),
    )

    result = nlu.parse("Actually Grade B onions.")

    assert result.is_correction is False


# 19. Out-of-scope request
def test_out_of_scope_request(nlu):
    mock_response(
        nlu,
        {
            "intent": "out_of_scope",
            "crop": None,
            "grade": None,
            "markets": [],
            "date": None,
            "unit": None,
            "is_correction": False,
        },
    )

    result = nlu.parse("Tell me a joke.")

    assert result.intent == "out_of_scope"
    assert result.crop is None
    assert result.markets == []


# 20. Missing information remains unset
def test_missing_fields_remain_none(nlu):
    mock_response(
        nlu,
        valid_payload(
            crop="tomato",
            markets=[],
            grade=None,
        ),
    )

    result = nlu.parse("Tomato price")

    assert result.crop == "tomato"
    assert result.grade is None
    assert result.markets == []
    assert result.unit is None


# 21. Explicit unit extraction
def test_price_per_quintal(nlu):
    mock_response(
        nlu,
        valid_payload(unit="quintal"),
    )

    result = nlu.parse(
        "What is the tomato price per quintal in Pune?"
    )

    assert result.unit == "quintal"


# 22. Malformed model output
def test_malformed_model_output_returns_default(nlu):
    nlu._generate = lambda messages: '{"intent": "get_price"'

    result = nlu.parse("Tomato price in Pune")

    assert result.intent == "unknown"
    assert result.crop is None

# 23. Market extraction when Qwen returns dictionaries
def test_market_dictionary_normalization(nlu):
    mock_response(
        nlu,
        valid_payload(
            markets=[
                {"name": "Pune", "type": "city"},
                {"name": "Nashik"},
            ],
        ),
    )

    result = nlu.parse(
        "Compare tomato prices in Pune and Nashik."
    )

    assert result.markets == ["Pune", "Nashik"]


# 24. Market follow-up classified correctly
def test_market_followup_overrides_out_of_scope(nlu):
    mock_response(
        nlu,
        {
            "intent": "out_of_scope",
            "crop": None,
            "grade": None,
            "markets": [{"name": "Mumbai"}],
            "date": None,
            "unit": None,
            "is_correction": False,
        },
    )

    previous_state = DialogueState(
        crop="tomato",
        grade="A",
        markets=["Pune"],
    )

    result = nlu.parse("What about Mumbai?", previous_state)

    assert result.intent == "get_price"
    assert result.markets == ["Mumbai"]
    assert result.crop is None


# 25. Previous markets are not copied during correction
def test_correction_does_not_copy_previous_market(nlu):
    mock_response(
        nlu,
        valid_payload(
            crop="onion",
            grade="B",
            markets=["Pune"],
            is_correction=True,
        ),
    )

    previous_state = DialogueState(
        crop="onion",
        grade="A",
        markets=["Pune"],
    )

    result = nlu.parse(
        "Actually Grade B onions.",
        previous_state,
    )

    assert result.grade == "B"
    assert result.is_correction is True
    assert result.markets == []


# 26. Clearly unrelated joke request
def test_joke_is_classified_out_of_scope(nlu):
    result = nlu.parse("Tell me a joke.")

    assert result.intent == "out_of_scope"
    assert result.crop is None
    assert result.markets == []