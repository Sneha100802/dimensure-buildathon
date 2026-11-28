# DimenSure: project context

DimenSure audits courier billing for online sellers. The seller uploads a product catalogue and a carrier billing file. The app finds shipments billed above the expected weight/cost, classifies each loss as RECOVERABLE (carrier error, dispute it) or PREVENTABLE (seller's own wrong catalogue dimensions or oversized packaging), and drafts a carrier dispute letter and packaging advice.

## Hard rules
1. ALL weight and money arithmetic is deterministic Python (pandas). The LLM never calculates or invents numbers. It only reads numbers the code produced.
2. Every LLM call must have an offline fallback (template/rule-based) so the app works with no API key or network.
3. Rate card (volumetric divisor, slab size, rate per slab) lives in config/rate_card.yaml. Never hardcode. These are illustrative assumptions, not any real carrier's terms; the UI must say so.
4. Colors: navy #0F1B33, teal #14B8A6 (recoverable), orange #F59E0B (preventable), red #E11D48 (losses).
5. Currency is INR, shown as Rs. with Indian digit grouping where practical.
6. Type hints, docstrings, small pure functions, pytest tests for the engine. No secrets in code; read keys from .env.
7. Keep it simple: one carrier format plus an AI column-mapping layer. No model training, no live carrier integrations. Streamlit only (no React).
8. LLM provider is Google Gemini via the google-genai SDK (from google import genai), key in GEMINI_API_KEY from .env. Model name is a single constant, default "gemini-3.1-flash-lite", backup "gemini-3.5-flash". Do NOT use gemini-3.8-flash (it times out). Use JSON output (response_mime_type="application/json" with a response schema), a 15-second request timeout (http_options=types.HttpOptions(timeout=15000)), cache every response, and fall back to rules/templates on any error, timeout or 429.
9. Workflow: make only the changes the current task asks for, run the tests after each task, and show the output.

## Standard schemas
catalogue: sku, name, length_cm, width_cm, height_cm, weight_kg
billing: awb, order_id, sku, date, charged_weight_kg, charged_amount, carrier_length_cm, carrier_width_cm, carrier_height_cm

## Core formulas
volumetric_kg = L*W*H / volumetric_divisor
chargeable_kg = max(actual_weight_kg, volumetric_kg)
slabs = ceil(chargeable_kg / slab_kg); billed_kg = slabs * slab_kg; cost = slabs * rate_per_slab

## Classification (per shipment)
- DUPLICATE: AWB appears more than once -> later occurrences are recoverable (full amount).
- CARRIER_ERROR (recoverable): charged_amount > expected cost computed from the CARRIER-RECORDED dimensions. Loss = charged - expected_carrier. Sub-cause: wrong divisor, or slab rounding error.
- PREVENTABLE: carrier dimensions are larger than catalogue dimensions and the charge matches the carrier-dimension calculation. Loss = charged - expected_declared. Sub-cause: CATALOGUE_WRONG if that SKU's carrier dimensions are consistent across shipments (low variation) and differ from the catalogue; OVERSIZED_BOX if they vary per shipment.
- OK: charge matches expectation.