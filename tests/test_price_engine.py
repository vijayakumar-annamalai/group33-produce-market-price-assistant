"""Automated tests for the agricultural market price engine.

Owner: VIJAYAKUMAR A
Student ID: 2025AB05226
"""

import pandas as pd
import pytest

from src.price_engine import PriceEngine, convert_price
from src.schemas import DialogueState, PriceRecord


@pytest.fixture(scope="module")
def engine():
    return PriceEngine()


def make_state(**overrides):
    """Create a valid query with optional overrides."""
    values = {
        "intent": "get_price",
        "crop": "tomato",
        "grade": "A",
        "markets": ["Pune"],
        "date": None,
        "unit": "kg",
    }
    values.update(overrides)
    return DialogueState(**values)


def sample_row(**overrides):
    """Create a valid synthetic dataset row."""
    row = {
        "crop": "tomato",
        "grade": "A",
        "market": "Pune",
        "price": 3500.0,
        "unit": "quintal",
        "date": "2026-12-01",
        "currency": "INR",
    }
    row.update(overrides)
    return row


def write_dataset(tmp_path, rows):
    """Create an isolated CSV test fixture."""
    path = tmp_path / "test_prices.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ==================================================
# CATEGORY 1: UNIT CONVERSION
# ==================================================

@pytest.mark.parametrize(
    "price,source,target,expected",
    [
        (35, "kg", "kg", 35),
        (35, "kg", "quintal", 3500),
        (35, "kg", "tonne", 35000),
        (3500, "quintal", "kg", 35),
        (3500, "quintal", "quintal", 3500),
        (3500, "quintal", "tonne", 35000),
        (35000, "tonne", "kg", 35),
        (35000, "tonne", "quintal", 3500),
        (35000, "tonne", "tonne", 35000),
        (40700, "metric ton", "kilograms", 40.70),
    ],
)
def test_unit_conversion(price, source, target, expected):
    assert convert_price(
        price, source, target
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "price",
    [0, -10, float("nan"), float("inf")],
)
def test_invalid_price_conversion(price):
    with pytest.raises(ValueError):
        convert_price(price, "kg")


def test_unsupported_conversion_unit():
    with pytest.raises(ValueError):
        convert_price(35, "kg", "litre")


def test_conversion_overflow():
    with pytest.raises(ValueError):
        convert_price(1e308, "kg", "tonne")


# ==================================================
# CATEGORY 2: PRICE RETRIEVAL
# ==================================================

def test_dataset_loads(engine):
    assert len(engine._data) == 375


def test_single_market_latest_price(engine):
    records = engine.query(make_state())

    assert len(records) == 1
    record = records[0]

    assert isinstance(record, PriceRecord)
    assert record.market == "Pune"
    assert record.crop == "tomato"
    assert record.grade == "A"
    assert record.date == "2026-12-05"
    assert record.currency == "INR"
    assert record.normalized_unit == "kg"
    assert record.normalized_price == pytest.approx(37.88)


def test_historical_price(engine):
    records = engine.query(
        make_state(date="2026-12-01")
    )

    assert len(records) == 1
    assert records[0].price == 40700
    assert records[0].unit == "tonne"
    assert records[0].normalized_price == pytest.approx(40.70)


def test_requested_quintal_price(engine):
    records = engine.query(
        make_state(
            date="2026-12-01",
            unit="quintal",
        )
    )

    assert records[0].normalized_unit == "quintal"
    assert records[0].normalized_price == pytest.approx(4070)


def test_requested_tonne_price(engine):
    records = engine.query(
        make_state(
            date="2026-12-01",
            unit="tonne",
        )
    )

    assert records[0].normalized_unit == "tonne"
    assert records[0].normalized_price == pytest.approx(40700)


def test_alias_and_case_normalization(engine):
    records = engine.query(
        make_state(
            crop=" TOMATOES ",
            grade="Grade A",
            markets=[" pUnE "],
            date="2026-12-01",
            unit="kilogram",
        )
    )

    assert len(records) == 1
    assert records[0].crop == "tomato"
    assert records[0].grade == "A"
    assert records[0].market == "Pune"
    assert records[0].normalized_price == pytest.approx(40.70)


def test_market_comparison(engine):
    records = engine.query(
        make_state(
            intent="compare_prices",
            markets=["Pune", "Nashik"],
        )
    )

    assert len(records) == 2
    assert [r.market for r in records] == ["Pune", "Nashik"]
    assert records[0].date == records[1].date
    assert all(r.normalized_unit == "kg" for r in records)

    cheapest = min(
        records,
        key=lambda r: r.normalized_price,
    )

    assert cheapest.market == "Nashik"

    difference = (
        records[0].normalized_price
        - records[1].normalized_price
    )

    assert difference == pytest.approx(0.21)


def test_market_order_preserved(engine):
    records = engine.query(
        make_state(
            markets=["Mumbai", "Pune", "Nashik"]
        )
    )

    assert [r.market for r in records] == [
        "Mumbai", "Pune", "Nashik"
    ]


def test_duplicate_requested_markets(engine):
    records = engine.query(
        make_state(
            markets=["Pune", "pune", "PUNE"]
        )
    )

    assert len(records) == 1


# ==================================================
# CATEGORY 3: QUERY VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"crop": None},
        {"crop": ""},
        {"grade": None},
        {"grade": "D"},
        {"markets": []},
        {"markets": [""]},
        {"markets": "Pune"},
        {"unit": "litre"},
        {"date": "2026-02-30"},
        {"crop": "mango", "date": "2026-02-30"},
    ],
)
def test_invalid_query(engine, overrides):
    with pytest.raises(ValueError):
        engine.query(make_state(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"crop": "mango"},
        {"markets": ["London"]},
        {"date": "2020-01-01"},
    ],
)
def test_unavailable_records(engine, overrides):
    assert engine.query(make_state(**overrides)) == []


# ==================================================
# CATEGORY 4: DATASET INTEGRITY
# ==================================================

def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        PriceEngine(tmp_path / "missing.csv")


def test_missing_dataset_column(tmp_path):
    row = sample_row()
    del row["price"]

    path = write_dataset(tmp_path, [row])

    with pytest.raises(ValueError, match="Missing columns"):
        PriceEngine(path)


def test_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"

    pd.DataFrame(
        columns=list(sample_row())
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="empty"):
        PriceEngine(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"price": -10},
        {"price": 0},
        {"price": "invalid"},
        {"unit": "litre"},
        {"currency": "USD"},
        {"date": "2026-02-30"},
        {"crop": None},
    ],
)
def test_invalid_dataset_values(tmp_path, overrides):
    path = write_dataset(
        tmp_path,
        [sample_row(**overrides)],
    )

    with pytest.raises(ValueError):
        PriceEngine(path)


def test_duplicate_dataset_records(tmp_path):
    path = write_dataset(
        tmp_path,
        [
            sample_row(),
            sample_row(market="pune"),
        ],
    )

    with pytest.raises(ValueError, match="duplicate"):
        PriceEngine(path)


# ==================================================
# CATEGORY 5: COMPARISON CONSISTENCY
# ==================================================

def test_latest_common_comparison_date(tmp_path):
    rows = [
        sample_row(
            market="Pune",
            date="2026-12-01",
            price=3500,
        ),
        sample_row(
            market="Pune",
            date="2026-12-02",
            price=3600,
        ),
        sample_row(
            market="Nashik",
            date="2026-12-01",
            price=3200,
        ),
    ]

    engine = PriceEngine(
        write_dataset(tmp_path, rows)
    )

    records = engine.query(
        make_state(
            intent="compare_prices",
            markets=["Pune", "Nashik"],
        )
    )

    assert len(records) == 2
    assert all(r.date == "2026-12-01" for r in records)
    assert records[0].normalized_price == 35
    assert records[1].normalized_price == 32


def test_no_common_comparison_date(tmp_path):
    rows = [
        sample_row(
            market="Pune",
            date="2026-12-01",
        ),
        sample_row(
            market="Nashik",
            date="2026-12-02",
        ),
    ]

    engine = PriceEngine(
        write_dataset(tmp_path, rows)
    )

    records = engine.query(
        make_state(
            markets=["Pune", "Nashik"]
        )
    )

    assert records == []


def test_partial_comparison_not_returned(engine):
    records = engine.query(
        make_state(
            markets=["Pune", "London"],
            date="2026-12-01",
        )
    )

    assert records == []


# ==================================================
# CATEGORY 6: DEFENSIVE VALIDATION EDGE CASES
# ==================================================

def test_non_string_unit_rejected():
    """Units must be strings, not numbers."""
    with pytest.raises(ValueError, match="Unit must be a string"):
        convert_price(35, 100, "kg")


def test_non_string_date_rejected(engine):
    """Date inputs must be strings."""
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        engine.query(
            make_state(date=20261201)
        )


def test_noncanonical_date_format_rejected(engine):
    """Compact ISO dates must not bypass YYYY-MM-DD validation."""
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        engine.query(
            make_state(date="20261201")
        )


def test_blank_market_in_dataset_rejected(tmp_path):
    """Whitespace-only market names are invalid."""
    path = write_dataset(
        tmp_path,
        [sample_row(market="   ")],
    )

    with pytest.raises(ValueError, match="empty market"):
        PriceEngine(path)
