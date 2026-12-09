# Natural Language Understanding (NLU) Module

**Owner:** DATLA HARIKA PADMA  
**Module:** Natural Language Understanding  
**Model:** Qwen2.5-3B-Instruct

## 1. Objective

The NLU module interprets user messages in the agricultural market price assistant and converts them into structured information.

It extracts:
- Intent
- Crop
- Grade
- Markets
- Date
- Measurement unit
- Correction indicator

The module does not retrieve or generate agricultural prices. Price retrieval is handled by the downstream Price Engine.

## 2. Model and Prompt Design

The module uses the Qwen2.5-3B-Instruct model through the Hugging Face Transformers library.

The tokenizer and model are loaded once per NLU instance and reused for subsequent queries.

The model uses the Qwen chat template and deterministic text generation.

The prompt instructs the model to:
- Extract entities from the current user message.
- Identify price enquiries and comparisons.
- Recognize explicit corrections.
- Use previous conversation context only for correction detection.
- Avoid inventing missing entities or prices.
- Return structured JSON without additional explanations.

## 3. Interface

The module implements the required interface:

`NLU.parse(message: str, state: DialogueState) -> NLUResult`

The returned NLUResult contains:
- intent
- crop
- grade
- markets
- date
- unit
- is_correction

Previous conversation values are not copied into the current NLU result. Context merging is the responsibility of the Dialogue Manager.

## 4. JSON Validation

The module extracts JSON from model responses and validates:
- JSON structure
- Allowed intent values
- Entity data types
- Market list structure
- Correction flag type

Malformed or invalid model responses are handled safely by returning a default NLUResult.

## 5. Entity Normalization

| Entity | Normalization |
|---|---|
| Crops | Lowercase singular names for supported aliases |
| Grades | Grade A/B/C converted to A/B/C |
| Markets | Whitespace normalization and title case |
| Dates | ISO format YYYY-MM-DD |
| Units | kg, quintal, tonne |

Missing or unsupported values are not invented.

Canonical market validation remains a limitation because the supplied project CSV currently contains only its header and no market records.

## 6. Testing and Evaluation

The NLU module was tested using mocked model generation to make unit tests deterministic.

**Unit test result: 22 passed.**

The real Qwen model was also demonstrated through the NLU notebook using the following scenarios:

1. Complete price enquiry.
2. Comparison between Pune and Nashik.
3. Follow-up market reference: Mumbai.
4. Correction from Grade A to Grade B onions.
5. Out-of-scope question.
6. Missing information.
7. Unit extraction.

The follow-up test verified that only the newly mentioned market was extracted. The correction test verified that the correction flag was set when previous conversation context was available.

Notebook: `notebooks/01_nlu_demo.ipynb`

## 7. Performance

Model loading time and individual inference timings are recorded in the demonstration notebook.

Record the actual measurements from the final successful notebook execution here.

## 8. Challenges and Resolutions

### Structured model output
Model responses must be valid JSON. A JSON extraction and validation step was implemented to handle malformed responses safely.

### Follow-up context
Previous values must not be copied into the current NLU result. The prompt was refined to provide previous context only for correction detection.

### Missing measurement units
The DialogueState schema has a default unit of kg. The NLU module was updated to ensure that a unit is returned only when explicitly mentioned in the current message.

### Market normalization
The available dataset contains no market records. Therefore, formatting normalization is implemented, but canonical market validation requires a populated dataset.

## 9. Limitations

- Model extraction is dependent on the quality of generated responses.
- Unit tests use mocked generation and do not independently establish model accuracy.
- Canonical market validation requires supported market reference data.
- Real model inference requires the configured model and runtime environment.
- The module does not retrieve prices or merge conversation state.

## 10. Evidence

- Unit test log: `evidence/test_results/harika_nlu_tests.txt`
- Model verification log: `evidence/test_results/harika_model_verification.txt`
- Screenshots: `evidence/screenshots/harika/`
- Demonstration notebook: `notebooks/01_nlu_demo.ipynb`

## 11. Commit Information

Update this section with the actual commit ID after committing the completed NLU contribution.