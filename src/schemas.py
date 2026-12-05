"""Shared data contracts for all application modules."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NLUResult:
    intent: str = "unknown"
    crop: Optional[str] = None
    grade: Optional[str] = None
    markets: list[str] = field(default_factory=list)
    date: Optional[str] = None
    unit: Optional[str] = None
    is_correction: bool = False


@dataclass
class DialogueState:
    intent: str = "unknown"
    crop: Optional[str] = None
    grade: Optional[str] = None
    markets: list[str] = field(default_factory=list)
    date: Optional[str] = None
    unit: str = "kg"


@dataclass
class DialogueDecision:
    action: str
    state: DialogueState
    message: Optional[str] = None


@dataclass
class PriceRecord:
    crop: str
    grade: str
    market: str
    price: float
    unit: str
    date: str
    normalized_price: float
    normalized_unit: str = "kg"
    currency: str = "INR"
