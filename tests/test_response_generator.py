"""Unit tests for src/response_generator.py using sample (mock) records."""
import re

from src.response_generator import DISCLAIMER, generate_response
from src.schemas import DialogueState, PriceRecord


def rec(market="Pune", price=3500.0, unit="quintal", norm=35.0, grade="A",
        date="2026-12-05", crop="tomato"):
    return PriceRecord(crop=crop, grade=grade, market=market, price=price,
                       unit=unit, date=date, normalized_price=norm)


def state(**kw):
    base = dict(intent="get_price", crop="tomato", grade="A", markets=["Pune"])
    base.update(kw)
    return DialogueState(**base)


def test_single_record_formatting():
    out = generate_response(state(), [rec()])
    for piece in ("Tomato", "Grade A", "2026-12-05", "Pune", "₹35.00 per kg"):
        assert piece in out


def test_requested_unit_quintal():
    out = generate_response(state(unit="quintal"), [rec()])
    assert "₹3,500.00 per quintal" in out


def test_multiple_markets_comparison():
    records = [rec("Pune", 3500.0, "quintal", 35.0), rec("Nashik", 3200.0, "quintal", 32.0)]
    out = generate_response(state(intent="compare_prices", markets=["Pune", "Nashik"]), records)
    assert "lowest is Nashik" in out and "highest is Pune" in out
    assert "difference ₹3.00 per kg" in out


def test_mixed_original_units_shown_consistently():
    records = [rec("Pune", 3500.0, "quintal", 35.0), rec("Mumbai", 32.0, "kg", 32.0)]
    out = generate_response(state(markets=["Pune", "Mumbai"]), records)
    assert "- Pune: ₹35.00 per kg (listed as ₹3,500.00 per quintal)" in out
    assert "- Mumbai: ₹32.00 per kg" in out
    assert "lowest is Mumbai" in out


def test_empty_records_explicit():
    out = generate_response(state(), [])
    assert "No price data is available" in out
    assert "tomato" in out and "Pune" in out
    assert "₹" not in out


def test_partial_records_report_missing_market():
    out = generate_response(state(markets=["Pune", "Nashik"]), [rec()])
    assert "- Pune:" in out
    assert "No data found for: Nashik." in out
    assert "Comparison" not in out


def test_unlike_dates_not_compared():
    records = [rec("Pune", date="2026-12-05"), rec("Pune", 3000.0, "quintal", 30.0, date="2026-12-04")]
    out = generate_response(state(), records)
    assert "not compared" in out and "Comparison" not in out


def test_unlike_grades_not_compared():
    records = [rec("Pune", grade="A"), rec("Nashik", 2800.0, "quintal", 28.0, grade="B")]
    out = generate_response(state(markets=["Pune", "Nashik"]), records)
    assert "not compared" in out and "Comparison" not in out


def test_equal_prices():
    records = [rec("Pune"), rec("Nashik")]
    out = generate_response(state(markets=["Pune", "Nashik"]), records)
    assert "same price" in out


def test_unsupported_intent_safe_response():
    out = generate_response(DialogueState(intent="out_of_scope"), [])
    assert "only help with produce market prices" in out
    assert "₹" not in out


def test_disclaimer_always_present():
    for recs in ([], [rec()], [rec(), rec("Nashik", 3200.0, "quintal", 32.0)]):
        assert DISCLAIMER in generate_response(state(), recs)


def test_only_retrieved_prices_appear():
    out = generate_response(state(), [rec()])
    amounts = set(re.findall(r"₹([\d,]+\.\d{2})", out))
    # normalized price and the record's own original price, nothing else
    assert amounts == {"35.00", "3,500.00"}


def test_record_in_requested_unit_uses_its_own_price():
    # engine value 3548 must not be replaced by rounded normalized 35.5 * 100
    r = rec("Pune", 3548.0, "quintal", 35.5)
    out = generate_response(state(unit="quintal"), [r])
    assert "\u20b93,548.00 per quintal" in out and "3,550.00" not in out


def test_real_engine_quintal_conversion():
    record = PriceRecord(
        crop="tomato",
        grade="A",
        market="Pune",
        price=40700.0,
        unit="tonne",
        date="2026-12-01",
        normalized_price=4070.0,
        normalized_unit="quintal",
        currency="INR",
    )

    query = state(
        unit="quintal",
        date="2026-12-01",
    )

    output = generate_response(query, [record])

    assert "₹4,070.00 per quintal" in output
    assert "₹40,700.00 per tonne" in output


def test_real_engine_comparison_in_quintals():
    records = [
        PriceRecord(
            crop="tomato",
            grade="A",
            market="Pune",
            price=40700.0,
            unit="tonne",
            date="2026-12-01",
            normalized_price=4070.0,
            normalized_unit="quintal",
        ),
        PriceRecord(
            crop="tomato",
            grade="A",
            market="Nashik",
            price=3800.0,
            unit="quintal",
            date="2026-12-01",
            normalized_price=3800.0,
            normalized_unit="quintal",
        ),
    ]

    query = state(
        intent="compare_prices",
        markets=["Pune", "Nashik"],
        unit="quintal",
        date="2026-12-01",
    )

    output = generate_response(query, records)

    assert "lowest is Nashik" in output
    assert "highest is Pune" in output
    assert "difference ₹270.00 per quintal" in output