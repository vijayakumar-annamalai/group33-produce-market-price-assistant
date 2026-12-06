import json
import re
from datetime import datetime
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_ID, MAX_INPUT_TOKENS, MAX_NEW_TOKENS
from src.schemas import DialogueState, NLUResult


class NLU:
    """Local LLM-based Natural Language Understanding module."""

    ALLOWED_INTENTS = {
        "get_price",
        "compare_prices",
        "unknown",
        "out_of_scope",
    }

    CROP_ALIASES = {
        "tomatoes": "tomato",
        "tomato": "tomato",
        "onions": "onion",
        "onion": "onion",
        "potatoes": "potato",
        "potato": "potato",
    }

    UNIT_ALIASES = {
        "kg": "kg",
        "kgs": "kg",
        "kilogram": "kg",
        "kilograms": "kg",
        "quintal": "quintal",
        "quintals": "quintal",
        "tonne": "tonne",
        "tonnes": "tonne",
    }

    def __init__(self):
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.device == "cuda":
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )

        if self.device == "cpu":
            self.model.to("cpu")

        self.model.eval()

    @staticmethod
    def _normalize_crop(crop):
        if not isinstance(crop, str) or not crop.strip():
            return None

        value = crop.strip().lower()
        return NLU.CROP_ALIASES.get(value, value)

    @staticmethod
    def _normalize_grade(grade):
        if not isinstance(grade, str):
            return None

        value = grade.strip().upper()
        match = re.fullmatch(r"GRADE\s*([ABC])", value)

        if match:
            return match.group(1)

        return value if value in {"A", "B", "C"} else None

    @staticmethod
    def _normalize_market(market):
        # Qwen may return either "Pune" or {"name": "Pune"}.
        if isinstance(market, dict):
            market = market.get("name")

        if not isinstance(market, str) or not market.strip():
            return None

        return " ".join(market.strip().split()).title()

    @staticmethod
    def _normalize_unit(unit):
        if not isinstance(unit, str) or not unit.strip():
            return None

        return NLU.UNIT_ALIASES.get(unit.strip().lower())

    @staticmethod
    def _normalize_date(value):
        if not isinstance(value, str) or not value.strip():
            return None

        formats = [
            "%Y-%m-%d",
            "%d-%m-%Y",
            "%d/%m/%Y",
            "%Y/%m/%d",
            "%d %B %Y",
            "%B %d, %Y",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(
                    value.strip(), fmt
                ).date().isoformat()
            except ValueError:
                continue

        return None

    @staticmethod
    def _extract_json(text):
        if not isinstance(text, str):
            return None

        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escaped = False

        for index in range(start, len(text)):
            char = text[index]

            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1

                if depth == 0:
                    try:
                        result = json.loads(text[start:index + 1])
                        return (
                            result
                            if isinstance(result, dict)
                            else None
                        )
                    except json.JSONDecodeError:
                        return None

        return None

    def _build_prompt(self, message, state):
        previous_context = {}

        if state is not None:
            previous_context = {
                "crop": getattr(state, "crop", None),
                "grade": getattr(state, "grade", None),
                "markets": getattr(state, "markets", None),
                "date": getattr(state, "date", None),
            }

        system_prompt = """
You are the NLU component of an agricultural market price assistant.

Extract information from the CURRENT user message.

Return ONLY one JSON object with these keys:
{
  "intent": "get_price",
  "crop": null,
  "grade": null,
  "markets": [],
  "date": null,
  "unit": null,
  "is_correction": false
}

Rules:
1. Extract only entities explicitly stated in the current message.
2. Markets MUST be an array of plain strings, not objects.
3. Example: "markets": ["Pune", "Nashik"].
4. Never copy previous entities into current entities.
5. Previous context is provided only to identify corrections
   and understand short follow-up messages.
6. "What about Mumbai?" is a relevant market follow-up,
   not an out-of-scope request.
7. For a market-only follow-up, extract only the new market.
8. Set is_correction true only when the user explicitly
   changes a previous value.
9. "Actually Grade B onions" is a correction.
10. Do not copy previous markets into correction output.
11. Use get_price for a price enquiry.
12. Use compare_prices for an explicit comparison.
13. Use out_of_scope for unrelated requests, such as jokes.
14. Use unknown only when a relevant request is unclear.
15. Do not infer units, dates or missing entities.
16. Never invent prices.
17. Use null for missing scalar values.
"""

        user_prompt = {
            "previous_context_for_interpretation_only": previous_context,
            "current_message": message,
        }

        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_prompt),
            },
        ]

    def _generate(self, messages):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )

        input_device = next(self.model.parameters()).device

        inputs = {
            key: value.to(input_device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )

    @staticmethod
    def _has_previous_context(state):
        return (
            state is not None
            and any(
                getattr(state, field, None)
                for field in ("crop", "grade", "markets", "date")
            )
        )

    @staticmethod
    def _is_out_of_scope_message(message):
        patterns = [
            r"\b(?:tell|say|make)\s+me\s+(?:a\s+)?joke\b",
            r"\b(?:joke|riddle|poem|story)\b",
            r"\bwho\s+won\s+the\s+(?:match|game)\b",
        ]

        return any(
            re.search(pattern, message, re.IGNORECASE)
            for pattern in patterns
        )

    def parse(
        self,
        message: str,
        state: Optional[DialogueState] = None,
    ) -> NLUResult:

        if not isinstance(message, str) or not message.strip():
            return NLUResult()

        try:
            # Deterministic handling of clearly unrelated requests.
            if self._is_out_of_scope_message(message):
                return NLUResult(intent="out_of_scope")

            messages = self._build_prompt(message, state)
            raw_output = self._generate(messages)
            data = self._extract_json(raw_output)

            if not isinstance(data, dict):
                return NLUResult()

            intent = data.get("intent", "unknown")

            if not isinstance(intent, str):
                intent = "unknown"

            intent = intent.strip().lower()

            if intent not in self.ALLOWED_INTENTS:
                intent = "unknown"

            crop = self._normalize_crop(data.get("crop"))
            grade = self._normalize_grade(data.get("grade"))

            raw_markets = data.get("markets", [])
            markets = []

            if isinstance(raw_markets, list):
                for item in raw_markets:
                    normalized = self._normalize_market(item)

                    if normalized and normalized not in markets:
                        markets.append(normalized)

            # Remove previous markets from correction output
            # unless the user explicitly mentions them again.
            if state is not None and data.get("is_correction") is True:
                previous_markets = getattr(state, "markets", []) or []

                explicit_message = message.lower()

                markets = [
                    market for market in markets
                    if (
                        market.lower() not in {
                            previous.lower()
                            for previous in previous_markets
                            if isinstance(previous, str)
                        }
                        or market.lower() in explicit_message
                    )
                ]

            extracted_date = self._normalize_date(data.get("date"))

            # Accept a unit only if it appears in the current message.
            unit_match = re.search(
                r"\b(?:kg|kgs|kilograms?|quintals?|tonnes?)\b",
                message,
                flags=re.IGNORECASE,
            )

            unit = (
                self._normalize_unit(unit_match.group(0))
                if unit_match
                else None
            )

            correction = data.get("is_correction", False)

            if not isinstance(correction, bool):
                correction = False

            if not self._has_previous_context(state):
                correction = False

            # A contextual market follow-up is a price enquiry,
            # even if the model mistakenly labels it out of scope.
            is_market_followup = (
                state is not None
                and self._has_previous_context(state)
                and bool(markets)
                and re.match(
                    r"^\s*(?:what|how)\s+about\b",
                    message,
                    flags=re.IGNORECASE,
                )
            )

            if is_market_followup:
                intent = "get_price"

            return NLUResult(
                intent=intent,
                crop=crop,
                grade=grade,
                markets=markets,
                date=extracted_date,
                unit=unit,
                is_correction=correction,
            )

        except Exception as exc:
            print(f"NLU parsing error: {exc}")
            return NLUResult()