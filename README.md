# Unified Booth Details Extraction Pipeline

A single, config-driven, GitHub-ready codebase for extracting Indian electoral roll first-page booth metadata across English and regional-script states.

## Architecture Overview

1. **Config-Driven State Setup (`configs/<STATE>.json`):** Specify state abbreviation, S3 prefixes, language (`auto` or explicit), Location Box field list/order, and optional ECI `eroll_params` path.
2. **S3 Sync (`core/s3_sync.py`):** Streams images via `s3.get_object` (safe under restricted IAM policies) with 16-thread downloads and AC prefetching.
3. **Adaptive Crop + Vertical Merge + OCR Router (`core/layout_parser.py`, `core/ocr_router.py`):**
   - Strips noisy page margins/footers and merges cropped panels vertically into a single composite image for fast, isolated single-pass OCR.
   - Auto-detects script when `language="auto"` and routes to `indra_ocr` (with `easyocr` / `pytesseract` fallbacks).
   - Recovers missed mandatory Location Box cells using **CLAHE contrast normalization + 1.5× upscale micro-crops**.
   - Streams source PDFs via `pymupdf` (`core/pdf_fallback.py`) when long section lists overflow onto Page 2.
4. **AC-Wise Gemini Text Cleaning + Independent Lookup Transliteration (`core/gemini_cleaner.py`):**
   - **Step A (AC Context Cleaning):** Sends extracted booth texts per AC (with `eroll_params` context) as compact text-only JSON to Gemini Flash Lite to fix cut-offs/typos (e.g., `ka Dara` / `K0d0ra` → clean regional form).
   - **Step B (Independent Booth Lookups):** Extracts unique cleaned tokens, checks **booth-pipeline-only** caches in `lookups/<lang>_translit_lookup.json` (never mixed with voter-roll lookups) + centralized glossaries (`glossaries/`), sends only unseen tokens to Gemini, and saves new mappings back to the lookup.
5. **Automated 8-Point QA Gate + Extensible State QC (`core/qa_gate.py`, `qc/`):**
   - Validates voter arithmetic, non-zero voters, suspicious small ending serials (`0/1/2`), non-empty Polling Station addresses, 6-digit PINs, noise prefixes, cross-column leaks, residual Indic Unicode in English columns, and duplicate `(AC, Part)` keys.
   - Plug in custom state rules via `qc/<state>_qc.py` without modifying `core/`.
6. **Deliverables (`core/exporter.py`):** Outputs `<STATE>_Booth_Data.csv` and `<STATE>_Booth_Details_DB.xlsx` (3 sheets: `booth_metadata_admin`, `booth_metadata`, `booth_metadata_polling_station`) without creating SQLite `.db` files.

## Quickstart

1. Copy `.env.example` to `.env` and fill in your AWS S3 credentials (and `GEMINI_API_KEY` for regional states).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add or pick a state config in `configs/` (copy `configs/_TEMPLATE.json` for a new state).
4. Run end-to-end AC-by-AC (recommended for immediate resumable outputs & growing lookup hits):
   ```bash
   python run.py --state TN --ac 1 5
   ```
   Or split into two stages (all OCR first, then Gemini cleaning + transliteration):
   ```bash
   python run.py --state MP --stage ocr --ac 1 10
   python run.py --state MP --stage clean --ac 1 10
   ```
5. Run tests:
   ```bash
   pytest tests/
   ```
