# Dialogue Manager Module

**Owner:** SUKRIT SARKAR (2025AB05235)  
**Branch:** `feature/dialogue`  
**Source:** `src/dialogue_manager.py`  
**Tests:** `tests/test_dialogue.py`  
**Demo:** `notebooks/02_dialogue_demo.ipynb`

## Purpose

The dialogue manager sits between NLU and the price engine. It keeps
session-specific context across turns, merges new entities from NLU,
asks for missing slots, rejects out-of-scope input, and emits a
`DialogueDecision` that tells downstream modules whether to query prices
or speak a clarification.

It does not fetch prices and must not invent market values.

## Interfaces

### Input

- **`NLUResult`** (`src/schemas.py`): one turn of structured NLU output.
  Only set fields that NLU actually extracted; leave others `None` /
  empty so the manager can merge with prior context.
- **`DialogueState`**: mutable session memory owned by the caller (UI /
  orchestrator). The manager returns an updated copy in the decision;
  the caller should replace their session state with `decision.state`
  after each turn.

### Output

- **`DialogueDecision`**:
  - **`action`**: `query` | `clarify` | `reject`
  - **`state`**: updated `DialogueState`
  - **`message`**: user-facing text for `clarify` / `reject`; `None` for
    `query`

### Core API

```python
class DialogueManager:
    def update(
        self,
        result: NLUResult,
        state: DialogueState,
    ) -> DialogueDecision:
        ...
```

### Intents and actions

| NLU intent (effective) | Condition | Action |
|------------------------|-----------|--------|
| `get_price` | crop, grade, ≥1 market | `query` |
| `get_price` | missing slot | `clarify` |
| `compare_prices` | crop, grade, ≥2 markets | `query` |
| `compare_prices` | only one market | `clarify` (second market) |
| `out_of_scope` | any | `reject` |
| `unknown` | no entities and no active price intent | `reject` |
| `unknown` | entities present | inherit prior `get_price` / `compare_prices` |

## State representation

`DialogueState` fields:

| Field | Role |
|-------|------|
| `intent` | Active task: `get_price`, `compare_prices`, or `unknown` until set |
| `crop` | Normalized crop name (singular, lowercase) |
| `grade` | `A`, `B`, or `C` |
| `markets` | Ordered list of canonical market names |
| `date` | ISO `YYYY-MM-DD` when supplied |
| `unit` | `kg` (default), `quintal`, or `tonne` |

Normalization is applied after each merge:

- Crops: lowercase, simple English plural → singular (e.g. `onions` → `onion`).
- Grades: uppercased A/B/C.
- Markets: alias table (e.g. `bombay` → `Mumbai`) or title case.
- Dates: kept only if ISO-shaped.
- Units: alias map then whitelist.

Default unit comes from `config.DEFAULT_UNIT` (`kg`). Date default for
price lookup is left to the price engine module; dialogue only stores an
explicit NLU date when provided.

## Transitions (per turn)

```text
NLUResult + DialogueState
        │
        ▼
   out_of_scope? ──yes──► reject (state unchanged)
        │ no
        ▼
   resolve intent (NLU or carry over session)
        │
        ▼
   unknown with no entities and no price intent? ──yes──► reject
        │
        ▼
   merge entities (correction vs follow-up)
        │
        ▼
   normalize state
        │
        ▼
   slots complete for intent? ──no──► clarify (partial state kept)
        │ yes
        ▼
      query
```

## Context retention

- Unmentioned slots are **not** cleared; prior values remain in the
  merged state.
- **`unknown` follow-ups** with only `markets` keep the session intent
  (`get_price` or `compare_prices`) and crop/grade.
- **`get_price`**: a new market list from NLU **replaces** markets
  (e.g. “What about Mumbai?” after Pune switches market to Mumbai).
- **`compare_prices`**: new markets are **appended** (deduplicated after
  normalization) so a comparison can grow across turns.

Example (also in the demo notebook):

1. Grade A tomato, Pune → `query`
2. What about Mumbai? → `query`; crop/grade unchanged; market Mumbai
3. Correction: Grade B onions → `query`; crop `onion`, grade `B`, market
   still Mumbai

## Clarification

When required slots are missing after merge:

| Missing | Message (summary) |
|---------|-------------------|
| crop | “Which crop would you like prices for?” |
| grade | “Which grade should I use: A, B, or C?” |
| market (none) | “Which market should I check?” / compare variant |
| second market (`compare_prices`) | “Which other market should I compare with?” |

Partial state is stored in `decision.state` so the next user turn can
fill the gap (`test_clarification_answer_completes_pending_request`).

## Corrections

When `NLUResult.is_correction` is `True`, only fields explicitly set
on the NLU result overwrite state (crop, grade, date, unit, markets if
non-empty). Unset fields are left unchanged so corrections do not wipe
context (e.g. keep Mumbai when correcting crop/grade only).

## Session isolation

- `DialogueManager` holds **no** per-user fields; isolation is by
  passing separate `DialogueState` instances per session.
- `update` works on a **copy** of the incoming state; the caller’s
  `state` object is not mutated in place (verified in tests).
- Market lists are copied when building state copies; append logic does
  not share list references across sessions.
- On `reject`, returned state is a copy of the input with no partial
  merge from the rejected turn.

## Test results

Command:

```bash
python -m pytest tests/test_dialogue.py -v
```

**Local run (2025-12-05):** 11 passed in 0.02s.

Full log: `evidence/test_results/sukrit_dialogue_tests.txt`

| Test | Result |
|------|--------|
| Complete enquiry | PASSED |
| Missing crop / grade / market (clarify) | PASSED |
| Follow-up market | PASSED |
| Correction | PASSED |
| Comparison (two markets) | PASSED |
| Comparison (one market → clarify) | PASSED |
| Out of scope | PASSED |
| Independent sessions | PASSED |
| Clarification answer | PASSED |

Re-run in BITS Prayogshala and refresh the evidence log if the course
requires lab-specific proof.

## Challenges and resolutions

1. **`unknown` vs reject** — Early treatment of `unknown` like
   `out_of_scope` broke market follow-ups. Fix: reject `unknown` only
   when NLU sends no entities and the session has no active price
   intent; otherwise inherit intent and merge entities.
2. **Market follow-up semantics** — Single-market enquiries replace the
   market list; comparisons append. Documented so NLU/price engine stay
   aligned.
3. **Plural crops from NLU** — Normalization maps `onions` → `onion` for
   consistent price-engine keys.

## Limitations

- No persistence across process restarts; session state lives in the
  orchestrator until wired to storage.
- Market aliases are a small static map, not dataset-driven.
- Invalid grades that do not parse to A/B/C trigger clarify, not a
  custom “unsupported grade” message.
- Compare intent with a single-market follow-up appends rather than
  replacing; team should confirm this matches product expectations.
- Unsupported crops/markets are not validated here; price engine /
  dataset owner should handle missing records.

## Evidence

| Artifact | Path |
|----------|------|
| Test log | `evidence/test_results/sukrit_dialogue_tests.txt` |
| Screenshots | `evidence/screenshots/sukrit/` (environment, branch, deps, baseline, S01–S05, dialogue tests) |
| Demo notebook | `notebooks/02_dialogue_demo.ipynb` |

## Commit IDs

Record after push to `feature/dialogue`, for example:

```bash
git log --oneline -3
```

Update this section with the dialogue-module commit hash(es) before
opening the pull request.