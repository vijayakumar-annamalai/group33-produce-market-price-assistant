"""Market price retrieval and normalization.

Owner: VIJAYAKUMAR A
Responsibilities:
- Load and validate synthetic market data.
- Retrieve matching price records.
- Normalize price units.
- Support market comparisons.
"""

from src.schemas import DialogueState, PriceRecord


class PriceEngine:
    def query(
        self,
        state: DialogueState
    ) -> list[PriceRecord]:
        raise NotImplementedError(
            "Price engine implementation pending."
        )
