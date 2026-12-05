# Synthetic Agricultural Market Price Dataset

## Purpose

This dataset supports the Group 33 Produce Market Price
Assistant developed for the BITS Pilani WILP
Conversational AI course.

## Data Source

All records are synthetically generated for academic
demonstration. They are not actual market observations
and must not be used for commercial decisions.

## Dataset Characteristics

- Records: 375
- Crops: 5
- Markets: 5
- Quality grades: 3
- Dates: 2026-12-01 to 2026-12-05
- Currency: INR
- Units: kg, quintal, tonne
- Random seed: 33

## Data Dictionary

| Field | Description |
|---|---|
| crop | Agricultural produce name |
| grade | Quality grade A, B or C |
| market | Market location |
| price | Synthetic price per specified unit |
| unit | kg, quintal or tonne |
| date | Synthetic observation date |
| currency | INR |

## Generation Method

Synthetic prices are calculated using crop base prices,
market multipliers, grade multipliers and seeded random
variation.

Prices are expressed using different units to demonstrate
deterministic price normalization.

## Unit Conversion

- 1 kg = 1 kg
- 1 quintal = 100 kg
- 1 tonne = 1000 kg

Normalized price = original price / kilograms per unit.

## Reproduction

Run from the project root:

    python scripts/generate_dataset.py

## Limitations

The dataset does not represent actual market prices,
seasonal trends, supply-demand conditions or forecasts.
