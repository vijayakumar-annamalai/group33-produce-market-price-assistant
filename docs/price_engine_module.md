# Market Price Engine – Individual Technical Documentation

**Project:** Group 33 – Produce Market Price Assistant  
**Contributor:** VIJAYAKUMAR A  
**Student ID:** 2025AB05226  
**Module:** Market Price Engine and Dataset  
**Development environment:** BITS Prayogshala, Python 3.12  
**Development branch:** `feature/price-engine`

## 1. Objective

The Market Price Engine retrieves and compares agricultural produce
prices from a structured CSV dataset.

It provides a deterministic source of price information for the
conversational application. The language-model component interprets
user requests, while the price engine performs factual lookup,
unit conversion, date selection and market comparison.

**Important:** The dataset is synthetic and intended only for
development, testing and demonstration. The system must not present
these records as live market prices.

## 2. Individual Responsibilities

Implemented and verified:

1. Synthetic market price dataset generation.
2. Dataset validation and integrity checking.
3. CSV-backed market price retrieval.
4. Unit normalization and conversion.
5. Latest common-date selection for multi-market comparisons.
6. Historical price lookup.
7. Crop, grade and market input normalization.
8. Missing-data and invalid-input handling.
9. Automated pytest tests and code coverage.
10. Executable JupyterLab demonstration notebook.

## 3. Technical Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Development environment | BITS Prayogshala / JupyterLab |
| Data storage | CSV |
| Data loading and filtering | pandas |
| Data models | Python dataclasses |
| Automated testing | pytest |
| Coverage measurement | pytest-cov |
| Version control | Git and GitHub |
| Demonstration | Jupyter notebook |

The price engine does not require GPU inference. The GPU is relevant
to the team's separate LLM-based natural-language understanding module.

## 4. Module Architecture

User message
    |
    v
Natural-language understanding module
    |
    v
Dialogue manager
    |
    v
DialogueState
    |
    v
PriceEngine.query(state)
    |
    +--> Validate and normalize input
    |
    +--> Filter synthetic CSV records
    |
    +--> Select date and verify all requested markets
    |
    +--> Normalize prices into one requested unit
    |
    v
List[PriceRecord]
    |
    v
Response-generation module

The price engine is intentionally separated from the language model.
A price returned to the user must originate from the validated
dataset rather than from model-generated numerical claims.

## 5. Implemented Files

| File | Purpose |
|---|---|
| `src/price_engine.py` | Price lookup, conversion and validation |
| `src/schemas.py` | Shared query and result dataclasses |
| `data/market_prices.csv` | Synthetic pricing records |
| `data/README.md` | Dataset specification and limitations |
| `scripts/generate_dataset.py` | Reproducible dataset generation |
| `scripts/demo_price_engine.py` | Terminal demonstration scenarios |
| `tests/test_price_engine.py` | Automated price engine tests |
| `notebooks/04_price_engine_demo.ipynb` | Executable module demonstration |

The shared schemas were defined during team project setup; this
module implements the price engine interface using those schemas.

## 6. Synthetic Dataset Design

The dataset contains 375 records across:

- Five crops: tomato, onion, potato, carrot and cabbage.
- Five markets: Pune, Nashik, Mumbai, Nagpur and Bengaluru.
- Three grades: A, B and C.
- Five dates: 2026-12-01 through 2026-12-05.
- Three possible source units: kg, quintal and tonne.
- Currency: INR.

The record count is:

5 crops × 5 markets × 3 grades × 5 dates = 375 records.

CSV columns:

`crop,grade,market,price,unit,date,currency`

A fixed random seed is used by the dataset generation script.
The generated values simulate differences in crops, grades, markets,
dates and reporting units. They are not observational market data.

The dataset must pass checks for missing fields, nonpositive prices,
unsupported units, invalid dates, currency mismatches and duplicate
crop-grade-market-date records.

## 7. Price Conversion Logic

Prices are normalized using:

- 1 quintal = 100 kg
- 1 tonne = 1000 kg

Formula:

`target_price = source_price / source_unit_kg * target_unit_kg`

Examples:

- INR 40,700 per tonne = INR 40.70 per kg.
- INR 40.70 per kg = INR 4,070 per quintal.

All conversion operations are performed using deterministic Python
logic. Invalid units, nonpositive prices, NaN, infinity and numerical
overflow are rejected.

The `PriceRecord` contains both the original source price/unit and
the converted `normalized_price`/`normalized_unit`.

Note: `normalized_price` represents the price in the user's requested
unit, which may be kg, quintal or tonne.

## 8. Retrieval and Comparison Rules

### Single-market retrieval

1. Validate crop, grade, market and requested unit.
2. Normalize supported aliases and capitalization.
3. Filter the CSV dataset.
4. If a date is specified, use that exact date.
5. Otherwise select the most recent available matching date.
6. Convert the matching price to the requested unit.
7. Return a structured `PriceRecord`.

### Multi-market comparison

1. Filter by crop, grade and all requested markets.
2. If a date is specified, require a record from every requested
   market on that date.
3. Otherwise identify the latest date common to all markets.
4. Return records only if all requested markets have matching data.
5. Preserve the order of requested markets.
6. Normalize all prices into the same requested unit.
7. Let the application compute the minimum and price difference.

This all-or-nothing rule avoids presenting incomplete comparisons
as though they covered every market requested by the user.

## 9. Input Validation and No-Fabrication Policy

Examples of supported normalization:

- `TOMATOES` → `tomato`
- `Grade A` → `A`
- `pUnE` → `Pune`
- `kilogram` → `kg`

Handling rules:

- Unsupported crop or unavailable matching records: return `[]`.
- Unavailable comparison market or date: return `[]`.
- Missing required market: raise `ValueError`.
- Invalid grade, unit or date: raise `ValueError`.
- Invalid dataset contents: reject dataset initialization.
- No matching record: never invent a price.

The dialogue manager and response generator will translate these
structured results into user-facing clarification or fallback text.

## 10. Automated Testing

The price engine has 56 passing automated tests covering:

- Unit conversion.
- Single-market and historical lookup.
- Multiple-market comparisons.
- Case and alias normalization.
- Query validation.
- Invalid and duplicate dataset records.
- Latest common-date selection.
- Partial comparison rejection.
- Defensive edge cases.

The full repository test run recorded 59 passing tests.

The latest price engine coverage report recorded:

| Metric | Result |
|---|---:|
| Executable statements | 119 |
| Missed statements | 0 |
| Statement coverage | 100% |

These are test results for the recorded development version, not
a guarantee about future code changes. Statement coverage is not
the same as exhaustive branch coverage.

## 11. Practical Challenges and Resolutions

### Challenge 1: Inconsistent source price units

The synthetic dataset deliberately mixes kg, quintal and tonne.

**Resolution:** Use a deterministic conversion function and return
both source and requested units in each result.

### Challenge 2: Misleading comparisons across different dates

Different markets may have observations on different dates.

**Resolution:** For requests without an explicit date, choose the
latest date present for every requested market. Return no results
if no common date exists.

### Challenge 3: Flexible natural-language inputs

User inputs may include different capitalization, plural crop names
or phrases such as "Grade A".

**Resolution:** Normalize supported crop aliases, grades, markets
and units before filtering the dataset.

### Challenge 4: Unavailable data and invalid requests

A conversational system must not fabricate a numerical answer.

**Resolution:** Return an empty result for unavailable records and
raise descriptive validation exceptions for malformed requests.

### Challenge 5: Defensive validation gaps

Initial automated tests reached 97% statement coverage.

**Resolution:** Inspect uncovered statements, add meaningful tests
for invalid unit types, date formats and blank market names, then
rerun the full suite. Recorded coverage increased to 100%.

## 12. Demonstration and Reproduction

From the project root, with pandas and pytest installed:

Generate the synthetic dataset if necessary:

`python scripts/generate_dataset.py`

Run terminal demonstration scenarios:

`python -m scripts.demo_price_engine`

Run price engine tests:

`python -m pytest tests/test_price_engine.py -q`

Run the complete repository tests:

`python -m pytest -q`

Measure price engine statement coverage:

`python -m pytest tests/test_price_engine.py --cov=src.price_engine --cov-report=term-missing`

Open and execute:

`notebooks/04_price_engine_demo.ipynb`

The notebook contains initialization, retrieval, comparison,
historical lookup, alias handling, missing-data checks,
input validation and automated test execution.

## 13. Evidence

Relevant evidence is stored in:

`evidence/screenshots/vijayakumar/`

Screenshots PE01–PE09 document environment verification,
initialization, retrieval, comparison, historical queries,
validation, automated tests, coverage and notebook execution.

Textual test results are stored in:

`evidence/test_results/`

Relevant individual commits on `feature/price-engine` document
dataset creation, implementation, testing, coverage improvements
and the executable demonstration notebook.

## 14. Limitations and Future Improvements

- Dataset is synthetic, not live market information.
- Only five crops and five markets are represented.
- Supported grades are A, B and C.
- Prices are rounded to two decimal places.
- The CSV is loaded during engine initialization; refresh requires
  recreating the engine instance.
- No forecasting or live market-feed ingestion is implemented.

Potential future enhancements include an authenticated market-data
API, additional crops and markets, freshness indicators and
persistent dataset versioning.

## 15. Conclusion

The Market Price Engine provides the structured and deterministic
data-processing layer of the Produce Market Price Assistant.

The implementation separates price lookup and calculation from
LLM-based language understanding, supports consistent multi-market
comparison and handles unavailable data without inventing prices.

Its recorded verification results are 56 passing module tests,
59 passing repository tests and 100% statement coverage.
