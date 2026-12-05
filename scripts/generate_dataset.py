"""Generate reproducible synthetic agricultural market prices."""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "market_prices.csv"

SEED = 33
rng = random.Random(SEED)

CROPS = {
    "tomato": 35.0,
    "onion": 30.0,
    "potato": 25.0,
    "carrot": 40.0,
    "cabbage": 22.0,
}

MARKETS = {
    "Pune": 1.00,
    "Nashik": 0.90,
    "Mumbai": 1.20,
    "Nagpur": 0.95,
    "Bengaluru": 1.10,
}

GRADES = {
    "A": 1.15,
    "B": 1.00,
    "C": 0.80,
}

UNITS = {
    "kg": 1,
    "quintal": 100,
    "tonne": 1000,
}

START_DATE = date(2026, 12, 1)
NUMBER_OF_DAYS = 5

FIELDS = [
    "crop",
    "grade",
    "market",
    "price",
    "unit",
    "date",
    "currency",
]


def generate_dataset():
    records = []

    for offset in range(NUMBER_OF_DAYS):
        market_date = START_DATE + timedelta(days=offset)

        for crop, base_price in CROPS.items():
            for market, market_factor in MARKETS.items():
                for grade, grade_factor in GRADES.items():

                    variation = rng.uniform(0.92, 1.08)

                    price_per_kg = round(
                        base_price
                        * market_factor
                        * grade_factor
                        * variation,
                        2,
                    )

                    unit = rng.choice(list(UNITS))

                    price = round(
                        price_per_kg * UNITS[unit],
                        2,
                    )

                    records.append({
                        "crop": crop,
                        "grade": grade,
                        "market": market,
                        "price": price,
                        "unit": unit,
                        "date": market_date.isoformat(),
                        "currency": "INR",
                    })

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )
        writer.writeheader()
        writer.writerows(records)

    print("AgriPrice AI - Synthetic Dataset")
    print("-" * 45)
    print("Random seed:", SEED)
    print("Crops:", len(CROPS))
    print("Markets:", len(MARKETS))
    print("Grades:", len(GRADES))
    print("Dates:", NUMBER_OF_DAYS)
    print("Records generated:", len(records))
    print("Output:", OUTPUT)
    print("Data source: SYNTHETIC")
    print("Dataset generation completed.")


if __name__ == "__main__":
    generate_dataset()
