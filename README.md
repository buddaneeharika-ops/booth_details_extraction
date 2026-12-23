# Booth Details Extraction Pipeline

Config-driven pipeline for extracting, cleaning, transliterating, QA-validating, and exporting Indian electoral roll cover-page metadata to CSV, 3-sheet Excel, and PostgreSQL.

## Requirements

- **Python 3.12+**
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Copy `.env.example` to `.env` and set your credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_BUCKET`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`, `MAX_BUDGET_USD`, and PostgreSQL `DB_*` variables for DB insertion).

## Architecture

1. **S3 Sync (`core/s3_sync.py`)**: Downloads AC first-page images using `ThreadPoolExecutor(max_workers=4)`.
2. **Adaptive Cropping & OCR (`core/layout_parser.py`, `core/ocr_router.py`)**:
   - Crops and merges header, sections, location box, polling station, and voter-count panels.
   - Detects script per AC when `language: "auto"` and routes to `indra_ocr` (with automatic fallback to `tesseract` if empty).
   - Extracts voter counts (`Voter Serial Number (Starting)`, `Voter Serial Number (Ending)`, `Male`, `Female`, `Third Gender`, `Total`) directly as read without back-filling missing boxes.
   - Reads `Year of Revision`, `Qualifying Date`, `Type of Revision`, `Date of Publication`, and `Identification of Electoral Roll` from the page, falling back only to the previous row's extracted header values when OCR misses a box.
3. **PDF Page-2 Fallback (`core/pdf_fallback.py`)**: Triggered when polling station details or voter counts are missing/invalid; reads the full page when polling-station details are missing, otherwise the top 55%.
4. **Text Cleaning & Transliteration (`core/gemini_cleaner.py`)**:
   - Deduplicates unique regional strings per AC and sends only text (not `eroll_params`) to Gemini (`x-goog-api-key` header) or OpenRouter.
   - Uses `eroll_params` to match official `Polling Station Name`s.
   - Offline fallback uses ITRANS transliteration (`indic-transliteration`) plus `glossaries/` and `lookups/`.
   - Typical LLM cost: ~**$2.75 USD** for ~80,700 booths (West Bengal).
5. **QA Gate (`core/qa_gate.py`)**:
   - Runs ~25 automated checks (voter arithmetic, zero/small serials, blank PS name/address, `BLANK_DATE_OF_PUBLICATION`, PIN format, noise prefixes, cross-column leaks, residual Indic/non-ASCII in English, bilingual parity, `MISSING_BOOTH_FROM_OUTPUT` against `eroll_params`).
   - Does not block CSV/Excel generation; writes `<STATE>_QA_Report.csv` and `<STATE>_QA_Failed_Booths.csv`.
6. **Export (`core/exporter.py`)**: Writes `<STATE>_Booth_Data.csv` (with regional columns) and `<STATE>_Booth_Details_DB.xlsx` (3 sheets: `booth_metadata_admin`, `booth_metadata`, `booth_metadata_polling_station`).

## Language Configs & Running

Configs in `configs/` are organized by roll language:
- `english.json` (`en`)
- `hindi.json` (`hi`)
- `malayalam.json` (`ml`)
- `bengali.json` (`bn`)
- `punjabi.json` (`pa`, Gurmukhi)
- `oriya.json` (`or`)

Pass `--state <STATE_ABB>` with `--lang <language>` so output folders, CSV/Excel rows, and DB `state_abb` use the real state code:

```bash
# Full run (OCR + Gemini cleaning + QA + CSV/Excel)
python run.py --state RJ --lang hindi --ac 1 10 --ocr-workers 4

# Offline $0 mode (no Gemini API calls)
python run.py --state KL --lang malayalam --ac 1 5 --offline

# Resume / clean only with budget cap and image cleanup
python run.py --state WB --lang bengali --stage clean --max-budget-usd 3.0 --cleanup-images
```

## Database Push (`db_insertion_booth_data/`)

Pushes `<STATE>_Booth_Details_DB.xlsx` into PostgreSQL (`booth_metadata`, `booth_metadata_admin`, `booth_metadata_polling_station`) inside a single all-or-nothing transaction per state, preserving existing `booth_latitude`, `booth_longitude`, and `location_type` values on upsert:

```bash
python db_insertion_booth_data/push_states_to_db.py --states WB --xlsx output/WB/WB_Booth_Details_DB.xlsx
```

## Tests

```bash
python -m unittest tests.test_pipeline_core -v
```
