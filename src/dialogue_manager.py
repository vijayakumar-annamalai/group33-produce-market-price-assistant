"""Dialogue management and conversation memory.

Owner: SUKRIT SARKAR
Responsibilities:
- Maintain conversational context.
- Handle follow-ups and corrections.
- Request missing information.
"""

from src.schemas import (
    NLUResult,
    DialogueState,
    DialogueDecision,
)


class DialogueManager:
    def update(
        self,
        result: NLUResult,
        state: DialogueState
    ) -> DialogueDecision:
        raise NotImplementedError(
            "Dialogue implementation pending."
        )
