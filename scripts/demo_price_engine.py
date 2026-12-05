"""Demonstrate the individual market price engine."""

from dataclasses import asdict

from src.price_engine import PriceEngine
from src.schemas import DialogueState


def main():
    engine = PriceEngine()

    scenarios = [
        (
            "TC01 - Single market price",
            DialogueState(
                intent="get_price",
                crop="tomato",
                grade="A",
                markets=["Pune"],
            ),
        ),
        (
            "TC02 - Market comparison",
            DialogueState(
                intent="compare_prices",
                crop="tomato",
                grade="A",
                markets=["Pune", "Nashik"],
            ),
        ),
        (
            "TC03 - Historical date",
            DialogueState(
                intent="get_price",
                crop="tomato",
                grade="A",
                markets=["Pune"],
                date="2026-12-01",
            ),
        ),
        (
            "TC04 - Price per quintal",
            DialogueState(
                intent="get_price",
                crop="tomato",
                grade="A",
                markets=["Pune"],
                date="2026-12-01",
                unit="quintal",
            ),
        ),
        (
            "TC05 - Case and alias normalization",
            DialogueState(
                intent="get_price",
                crop="TOMATOES",
                grade="Grade A",
                markets=["pUnE"],
                date="2026-12-01",
                unit="kilogram",
            ),
        ),
        (
            "TC06 - Unsupported crop",
            DialogueState(
                intent="get_price",
                crop="mango",
                grade="A",
                markets=["Pune"],
            ),
        ),
        (
            "TC07 - Unavailable date",
            DialogueState(
                intent="get_price",
                crop="tomato",
                grade="A",
                markets=["Pune"],
                date="2020-01-01",
            ),
        ),
        (
            "TC08 - Missing market",
            DialogueState(
                intent="get_price",
                crop="tomato",
                grade="A",
            ),
        ),
    ]

    print("=" * 65)
    print("AgriPrice AI - Market Price Engine Demonstration")
    print("Owner: VIJAYAKUMAR A - 2025AB05226")
    print("Data source: SYNTHETIC")
    print("=" * 65)

    for title, state in scenarios:
        print("\n" + "-" * 65)
        print(title)
        print("Input:", asdict(state))

        try:
            records = engine.query(state)

            if not records:
                print("Result: No matching records.")
                continue

            for record in records:
                print(
                    f"{record.market}: "
                    f"{record.currency} "
                    f"{record.price:,.2f}/"
                    f"{record.unit}"
                )

                print(
                    f"Converted: "
                    f"{record.currency} "
                    f"{record.normalized_price:,.2f}/"
                    f"{record.normalized_unit}"
                )

                print(
                    f"Crop: {record.crop} | "
                    f"Grade: {record.grade} | "
                    f"Date: {record.date}"
                )

            if len(records) > 1:
                cheapest = min(
                    records,
                    key=lambda r: r.normalized_price,
                )

                highest = max(
                    records,
                    key=lambda r: r.normalized_price,
                )

                difference = round(
                    highest.normalized_price
                    - cheapest.normalized_price,
                    2,
                )

                print("Lowest price:", cheapest.market)

                print(
                    f"Price difference: INR "
                    f"{difference:,.2f}/"
                    f"{cheapest.normalized_unit}"
                )

        except ValueError as exc:
            print("Validation error:", exc)

    print("\n" + "=" * 65)
    print("Demonstration completed.")
    print("All prices are synthetic.")
    print("=" * 65)


if __name__ == "__main__":
    main()
