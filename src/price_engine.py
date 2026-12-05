"""Deterministic agricultural market price retrieval.

Owner: VIJAYAKUMAR A
Student ID: 2025AB05226

Responsibilities:
- Load and validate synthetic market data.
- Retrieve matching price records.
- Normalize agricultural price units.
- Support consistent market comparisons.
"""

import math
from datetime import date
from pathlib import Path

import pandas as pd

from config import DATA_PATH, DEFAULT_CURRENCY
from src.schemas import DialogueState, PriceRecord


UNIT_FACTORS = {
    "kg": 1,
    "quintal": 100,
    "tonne": 1000,
}

UNIT_ALIASES = {
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "quintal": "quintal",
    "quintals": "quintal",
    "qtl": "quintal",
    "tonne": "tonne",
    "tonnes": "tonne",
    "metric ton": "tonne",
    "metric tons": "tonne",
}

CROP_ALIASES = {
    "tomatoes": "tomato",
    "onions": "onion",
    "potatoes": "potato",
    "carrots": "carrot",
    "cabbages": "cabbage",
}

REQUIRED_COLUMNS = [
    "crop",
    "grade",
    "market",
    "price",
    "unit",
    "date",
    "currency",
]

def normalize_unit(unit: str) -> str:
    """Return a canonical supported unit."""

    if not isinstance(unit, str):
        raise ValueError("Unit must be a string.")

    normalized = UNIT_ALIASES.get(
        unit.strip().lower()
    )

    if normalized is None:
        raise ValueError(
            f"Unsupported unit: {unit}. "
            "Supported units: kg, quintal, tonne."
        )

    return normalized


def normalize_crop(crop: str) -> str:
    """Normalize crop names and common plurals."""

    if not isinstance(crop, str) or not crop.strip():
        raise ValueError("Crop is required.")

    crop = crop.strip().lower()

    return CROP_ALIASES.get(crop, crop)


def normalize_grade(grade: str) -> str:
    """Normalize quality grades to A, B or C."""

    if not isinstance(grade, str):
        raise ValueError("Grade is required.")

    grade = grade.strip().upper()

    if grade.startswith("GRADE "):
        grade = grade[6:].strip()

    if grade not in {"A", "B", "C"}:
        raise ValueError(
            f"Unsupported grade: {grade}."
        )

    return grade


def normalize_date(value: str) -> str:
    """Validate an ISO calendar date."""

    if not isinstance(value, str):
        raise ValueError(
            "Date must use YYYY-MM-DD format."
        )

    value = value.strip()

    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid date: {value}. "
            "Use YYYY-MM-DD."
        ) from exc

    if parsed.isoformat() != value:
        raise ValueError(
            "Date must use YYYY-MM-DD format."
        )

    return parsed.isoformat()


def convert_price(
    price: float,
    source_unit: str,
    target_unit: str = "kg",
) -> float:
    """Convert a price between supported units."""

    source = normalize_unit(source_unit)
    target = normalize_unit(target_unit)

    price = float(price)

    if not math.isfinite(price) or price <= 0:
        raise ValueError(
            "Price must be finite and positive."
        )

    converted = (
        price
        / UNIT_FACTORS[source]
        * UNIT_FACTORS[target]
    )

    if not math.isfinite(converted):
        raise ValueError(
            "Converted price exceeds supported range."
        )

    return round(converted, 2)


class PriceEngine:
    """Load validated data and retrieve price records."""

    def __init__(
        self,
        data_path: str | Path = DATA_PATH,
    ):
        self.data_path = Path(data_path)
        self._data = self._load_data()

    def _load_data(self) -> pd.DataFrame:
        """Read and validate the source CSV."""

        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.data_path}"
            )

        df = pd.read_csv(self.data_path)

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        df = df[REQUIRED_COLUMNS].copy()

        if df.empty:
            raise ValueError("Dataset is empty.")

        if df.isna().any().any():
            raise ValueError(
                "Dataset contains missing values."
            )

        df["crop"] = df["crop"].map(normalize_crop)
        df["grade"] = df["grade"].map(normalize_grade)
        df["unit"] = df["unit"].map(normalize_unit)
        df["date"] = df["date"].map(normalize_date)

        df["market"] = (
            df["market"]
            .astype(str)
            .str.strip()
        )

        if df["market"].eq("").any():
            raise ValueError(
                "Dataset contains empty market names."
            )

        df["market_key"] = (
            df["market"].str.casefold()
        )

        df["currency"] = (
            df["currency"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        if not df["currency"].eq(
            DEFAULT_CURRENCY
        ).all():
            raise ValueError(
                "Dataset contains unsupported currency."
            )

        df["price"] = pd.to_numeric(
            df["price"],
            errors="coerce",
        )

        if not df["price"].map(
            lambda p: math.isfinite(p) and p > 0
        ).all():
            raise ValueError(
                "Dataset contains invalid prices."
            )

        duplicate_keys = [
            "crop",
            "grade",
            "market_key",
            "date",
        ]

        if df.duplicated(
            subset=duplicate_keys
        ).any():
            raise ValueError(
                "Dataset contains duplicate records."
            )

        return df

    def query(
        self,
        state: DialogueState,
    ) -> list[PriceRecord]:
        """Retrieve matching records in requested units.

        If no date is supplied, select the latest date
        common to all requested markets.

        Unsupported crops, markets or unavailable dates
        return an empty list.
        """

        crop = normalize_crop(state.crop)
        grade = normalize_grade(state.grade)
        target_unit = normalize_unit(state.unit)

        if not isinstance(state.markets, list):
            raise ValueError(
                "Markets must be supplied as a list."
            )

        if not state.markets:
            raise ValueError(
                "At least one market is required."
            )

        if any(
            not isinstance(m, str) or not m.strip()
            for m in state.markets
        ):
            raise ValueError(
                "Market names must be non-empty strings."
            )

        markets = list(dict.fromkeys(
            market.strip().casefold()
            for market in state.markets
        ))

        requested_date = (
            normalize_date(state.date)
            if state.date is not None
            else None
        )

        df = self._data

        matches = df.loc[
            df["crop"].eq(crop)
            & df["grade"].eq(grade)
            & df["market_key"].isin(markets)
        ].copy()

        if matches.empty:
            return []

        if requested_date is not None:
            selected_date = requested_date
        else:
            market_dates = [
                set(
                    matches.loc[
                        matches["market_key"].eq(market),
                        "date",
                    ]
                )
                for market in markets
            ]

            common_dates = set.intersection(
                *market_dates
            )

            if not common_dates:
                return []

            selected_date = max(common_dates)

        matches = matches.loc[
            matches["date"].eq(selected_date)
        ]

        available_markets = set(
            matches["market_key"]
        )

        if not set(markets).issubset(
            available_markets
        ):
            return []

        market_order = {
            market: index
            for index, market in enumerate(markets)
        }

        matches = (
            matches.assign(
                market_order=matches[
                    "market_key"
                ].map(market_order)
            )
            .sort_values("market_order")
        )

        records = []

        for row in matches.itertuples(index=False):
            records.append(
                PriceRecord(
                    crop=row.crop,
                    grade=row.grade,
                    market=row.market,
                    price=float(row.price),
                    unit=row.unit,
                    date=row.date,
                    normalized_price=convert_price(
                        row.price,
                        row.unit,
                        target_unit,
                    ),
                    normalized_unit=target_unit,
                    currency=row.currency,
                )
            )

        return records
