# DimenSure

[![tests](https://github.com/Sneha100802/dimensure-buildathon/actions/workflows/tests.yml/badge.svg)](https://github.com/Sneha100802/dimensure-buildathon/actions/workflows/tests.yml)

Online sellers can lose money when couriers repeat charges, bill the wrong weight slab, or charge for excess packaging volume. DimenSure audits a product catalogue against a carrier bill and shows which charges you can investigate and which packaging or catalogue changes may prevent future losses.

## How it works

1. Upload a catalogue and billing file, or choose **Load sample data**. Review the proposed column mappings and confirm the audit.
2. Python computes volumetric weight from length × width × height ÷ divisor, takes the greater of volumetric and actual weight, rounds up to the next slab, and applies the assumed rate. It computes expectations using both catalogue and carrier-recorded dimensions.
3. Duplicate AWBs and carrier billing discrepancies are recoverable findings. Charges consistent with larger carrier dimensions can be preventable. Consistent measurements across shipments point to catalogue discrepancies, while more variable measurements point to oversized packaging.
4. Inspect shipment evidence, review per-SKU advice, and export flagged rows or a fillable claim PDF. Amounts are in INR.

## Architecture

| Component | Responsibility |
|---|---|
| `app.py`, `.streamlit/config.toml` | Streamlit workflow, session-scoped caches, dashboard and exports |
| `dimensure/inputs.py`, `dimensure/schema.py` | Bounded CSV/XLSX parsing, data validation and source row numbers |
| `config/rate_card.yaml`, `config/couriers.yaml`, `dimensure/config.py` | Illustrative rate assumptions, courier presets, and validation |
| `dimensure/engine.py`, `dimensure/classify.py` | Deterministic weight, cost, loss, and evidence calculations using NumPy and pandas |
| `dimensure/ai.py` | Optional Gemini mapping and drafting, local JSON validation, and offline fallbacks |
| `dimensure/dispute.py` | Editable claim PDFs and CSV/XLSX exports |
| `scripts/make_data.py`, `data/` | Seeded sample fixtures and row-level ground truth |

## Setup and run locally

Use Python 3.13. From the repository root on macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app runs offline by default. To enable Gemini, create a local `.env` from `.env.example` and set `GEMINI_API_KEY`, or inject that variable through your deployment's secret store. Keep the real key out of Git and Docker build arguments. With Gemini enabled, mapping sends column names and up to three sample rows, explanations send only aggregates, and letter generation sends placeholders. Python inserts audited quantities and shipment details locally. Requests have timeouts and a backup model, with offline rules or templates available if Gemini fails. Validated responses are cached under `.cache/` by default. Use `DIMENSURE_AI_CACHE_DIR` to select another directory.

## Docker

```bash
docker build -t dimensure .
docker run --rm -p 127.0.0.1:8501:8501 dimensure
```

Open `http://localhost:8501`. The container runs as a non-root user and checks Streamlit’s health endpoint. To enable Gemini, add `--env-file .env` before the image name. The build context excludes local credentials and caches.

## Run tests

```bash
python -m pytest -q
```

The suite runs offline and covers input validation, audit calculations, exports, Streamlit, AI fallbacks, and detectable secrets in Git files and reachable history. The performance test measures uncached CSV parsing, validation, the catalogue join, classification and summaries for 50,000 billing rows. It requires a run under five seconds and excludes browser rendering, Gemini calls and document downloads.

## Sample-data guide

Choose **Load sample data** or **Load second sample**, then **Confirm mapping and audit**. Both pair `data/catalogue.csv` with the same 500 billing rows for 25 SKUs, including duplicates. The first billing sample varies header names and formats for dates, weights and prices. The second uses grams and a single `LxWxH` column in centimetres. The standard export is `data/billing.csv`.

Use **Courier preset** to fill the rate card from an illustrative example, then edit any field. Select **Default audit rates** to reproduce the sample totals. Loading a sample leaves your active rate assumptions in place.

Using the shipped assumptions, the audit flags 115 rows and estimates Rs. 7,560.00 in losses, split into Rs. 1,880.00 recoverable and Rs. 5,680.00 preventable. `data/ground_truth.csv` identifies planted errors by billing row so repeated AWBs remain distinguishable. Regenerate the fixtures with `python scripts/make_data.py`.

## Limitations and assumptions

- **All rates are illustrative assumptions.** The defaults are a 5,000 volumetric divisor, 0.5 kg slabs and Rs. 40 per slab. Confirm actual carrier terms before submitting a claim. The model excludes taxes, surcharges, zone and service tariffs, and contractual dispute rules.
- Upload a comma-delimited UTF-8 CSV or an XLSX workbook with the headers and data on its first worksheet. Each file is limited to 32 MB, 50,000 data rows, 128 columns and 4,096 characters per value. Expanded XLSX archives have a 128 MiB limit. Store identifiers as text to preserve leading zeroes. Timestamps with an explicit offset are normalised to UTC.
- The engine uses catalogue actual weight and compares measurements in length, width and height order. An unfamiliar SKU remains visible with an incomplete comparison. A repeated AWB can still be identified directly from the bill. The charge implies a divisor range because of slab rounding. Carrier records are needed to confirm the underlying setting.
- Monthly savings use the loss observed in the uploaded period. Catalogue corrections improve the estimate. Realising those savings requires a packaging or billing change.
- Workbook decoding, large exports, concurrent sessions and Gemini latency vary by deployment. The app pages shipment results and prepares larger exports on demand.
- Audit data is session-scoped. The app has no built-in authentication, multi-tenant storage or historical audit database. Use access controls and HTTPS for shared deployments, and manage the local AI response cache as application data.
