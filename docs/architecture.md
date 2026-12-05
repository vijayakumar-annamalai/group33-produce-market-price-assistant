# System Architecture

User Input
-> Conversational Interface
-> Local LLM / NLU
-> Dialogue Manager
-> Market Price Engine
-> Response Generator
-> User Response

The dialogue manager maintains session-specific context.

The price engine retrieves records from a synthetic CSV
dataset and performs deterministic price normalization.

The LLM interprets user requests. It must not invent
market prices.

Missing information triggers clarification rather than
an unsupported price response.

Status: Initial architecture scaffold.
