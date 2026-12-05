"""Grounded response generation.

Owner: VISHAL SINGH TOMAR
Responsibilities:
- Format retrieved market prices.
- Present normalized comparisons.
- Handle unavailable data.
"""

from src.schemas import DialogueState, PriceRecord


def generate_response(
    state: DialogueState,
    records: list[PriceRecord]
) -> str:
    raise NotImplementedError(
        "Response generation implementation pending."
    )
