"""Natural language understanding module.

Owner: DATLA HARIKA PADMA
Responsibilities:
- Load the local Qwen model.
- Extract intent and entities.
- Validate structured model output.
"""

from src.schemas import NLUResult, DialogueState


class NLU:
    def parse(
        self,
        message: str,
        state: DialogueState
    ) -> NLUResult:
        raise NotImplementedError(
            "NLU implementation pending."
        )
