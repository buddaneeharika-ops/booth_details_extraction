import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys

import cv2
import numpy as np
import openpyxl

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import core.gemini_cleaner as gc
from core.config_loader import load_state_config
from core.exporter import rebuild_excel_from_csv, write_ac_to_csv
from core.gemini_cleaner import (
    BudgetLimitExceeded,
    BudgetTracker,
    apply_glossary_and_lookup,
    extract_unique_indic_tokens,
    load_glossaries,
    load_independent_lookup,
    save_independent_lookup,
)
from core.layout_parser import (
    apply_clahe_upscale,
    build_cropped_merged_image,
    detect_adaptive_bands,
    map_merged_lines_to_original,
    normalize_digits,
    parse_cropped_merged_page,
)
from core.ocr_router import detect_script_from_text, select_ocr_engine
from core.qa_gate import run_qa_gate


class TestUnifiedBoothPipeline(unittest.TestCase):
    def test_config_loader_and_dynamic_columns(self):
        tn = load_state_config("english", state_abb="TN")
        self.assertEqual(tn.state_abb, "TN")
        self.assertFalse(tn.dual_language)
        self.assertIn("Ward No.", tn.csv_columns)
        self.assertFalse(tn.include_sqlite)

        mp = load_state_config("hindi", state_abb="MP")
        self.assertEqual(mp.state_abb, "MP")
        self.assertTrue(mp.dual_language)
        self.assertIn("Tehsil_hindi", mp.csv_columns)
        self.assertIn("Polling Station Address_hindi", mp.csv_columns)
        self.assertNotIn("PIN Code_hindi", mp.csv_columns)

    def test_ocr_router_and_script_detection(self):
        self.assertEqual(detect_script_from_text("Panchayat Union School Egumadurai"), "en")
        self.assertEqual(detect_script_from_text("शासकीय प्राथमिक विद्यालय खिरखिरी"), "hi")
        self.assertEqual(detect_script_from_text("ਸਰਕਾਰੀ ਪ੍ਰਾਇਮਰੀ ਸਕੂਲ ਬਸਰੂਪ"), "pa")
        self.assertEqual(select_ocr_engine("en"), "indra_ocr")
        self.assertEqual(select_ocr_engine("hi"), "indra_ocr")
        self.assertEqual(select_ocr_engine("en", "tesseract"), "tesseract")

    def test_cropped_merged_and_coord_mapping_and_clahe(self):
        gray = np.full((1000, 800), 255, dtype=np.uint8)
        bands = detect_adaptive_bands(gray)
        merged, cmap = build_cropped_merged_image(gray, bands, sep_height=24)
        self.assertLess(merged.shape[1], 800)
        self.assertEqual(len(cmap), 2)

        body = cmap[1]
        fake_lines = [{
            "text": "Sample",
            "box": [10, body["merged_y1"] + 20, 100, body["merged_y1"] + 40],
            "cx": 55.0,
            "cy": float(body["merged_y1"] + 30),
        }]
        orig = map_merged_lines_to_original(fake_lines, cmap)
        self.assertEqual(len(orig), 1)
        self.assertEqual(orig[0]["panel"], "BODY")
        self.assertEqual(orig[0]["box"][1], body["src_y1"] + 20)

        strip = np.full((50, 400), 200, dtype=np.uint8)
        up = apply_clahe_upscale(strip, scale=1.5)
        self.assertEqual(up.shape, (75, 600))

    def test_independent_lookup_and_glossary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(gc, "LOOKUPS_DIR", tmp_path):
                save_independent_lookup("hi", {"खिरखिरी": "Khirkhiri"})
                lk = load_independent_lookup("hi")
                self.assertEqual(lk["खिरखिरी"], "Khirkhiri")

                _common, hi_gl = load_glossaries("hi")
                out = apply_glossary_and_lookup("शा. प्रा. शा. भवन खिरखिरी", "hi", lk, hi_gl)
                self.assertEqual(out, "Govt. Primary School Building Khirkhiri")

                _common, pa_gl = load_glossaries("pa")
                out_pa = apply_glossary_and_lookup("Garalaj Sini. Secondary School Fatehgar̤h", "pa", {}, pa_gl)
                self.assertEqual(out_pa, "Girls Senior Secondary School Fatehgarh")

                toks = extract_unique_indic_tokens(["ग्राम खिरखिरी", "ग्राम- खिरखिरी"])
                self.assertIn("ग्राम", toks)
                self.assertIn("खिरखिरी", toks)

    def test_qa_gate_catches_all_error_classes(self):
        cfg = load_state_config("english", state_abb="TN")
        bad_rows = [
            {
                "Assembly Constituency": 1,
                "Assembly Constituency Name": "Sheopur",
                "Parliamentary Constituency": 1,
                "Parliamentary Constituency Name": "Morena",
                "Part Number": 1,
                "Main Town or Village": "1 Ichhapura",
                "Post Office": "AREA",
                "District": "THIRUVALLUR",
                "PIN Code": "60120",
                "Polling Station Name": "1 - School",
                "Polling Station Address": "",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 2,
                "Number of Male Voters": 100,
                "Number of Female Voters": 100,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 0,
            },
            {
                "Assembly Constituency": 1,
                "Assembly Constituency Name": "Sheopur",
                "Parliamentary Constituency": 1,
                "Parliamentary Constituency Name": "Morena",
                "Part Number": 1,
                "Main Town or Village": "ग्राम",
                "Post Office": "PO",
                "District": "THIRUVALLUR",
                "PIN Code": "601201",
                "Polling Station Name": "1 - School",
                "Polling Station Address": "Valid Addr",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 500,
                "Number of Male Voters": 250,
                "Number of Female Voters": 250,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 500,
            },
        ]
        qa = run_qa_gate(bad_rows, cfg)
        codes = {f["check"] for f in qa["flags"]}
        expected = {
            "DUPLICATE_KEY", "VOTER_MATH_MISMATCH", "ZERO_TOTAL_VOTERS",
            "SUSPICIOUS_SERIAL_END", "BLANK_PS_ADDRESS", "INVALID_PIN",
            "LOC_NOISE_PREFIX", "CROSS_COLUMN_LEAK", "RESIDUAL_INDIC_UNICODE",
        }
        self.assertTrue(expected.issubset(codes), f"Missing flags: {expected - codes}")

    def test_exporter_csv_and_3sheet_excel_no_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_state_config("english", state_abb="LD")
            cfg.output_dir = tmp_path
            cfg.csv_path = tmp_path / "LD_Booth_Data.csv"
            cfg.xlsx_path = tmp_path / "LD_Booth_Details_DB.xlsx"

            rows = [{col: "" for col in cfg.csv_columns}]
            rows[0].update({
                "Parliamentary Constituency": 1,
                "Parliamentary Constituency Name": "LAKSHADWEEP (ST)",
                "Assembly Constituency": 1,
                "Assembly Constituency Name": "LAKSHADWEEP (ST)",
                "Part Number": 1,
                "Year of Revision": 2026,
                "Main Town or Village": "BITRA ISLAND",
                "District": "LAKSHADWEEP",
                "PIN Code": "682555",
                "Polling Station Name": "1 - Govt. Senior Basic School",
                "Polling Station Address": "Govt. Senior Basic School, Bitra",
                "Special Status of Polling Station": "General",
                "Number of Auxiliary Polling Stations": 0,
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 250,
                "Number of Male Voters": 120,
                "Number of Female Voters": 130,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 250,
                "Issuing Authority": "Electoral Registration Officer",
            })
            write_ac_to_csv(rows, cfg, ac_num=1)
            cnt = rebuild_excel_from_csv(cfg)
            self.assertEqual(cnt, 1)
            self.assertTrue(cfg.csv_path.exists())
            self.assertTrue(cfg.xlsx_path.exists())
            self.assertEqual(list(tmp_path.glob("*.db")), [])

            wb = openpyxl.load_workbook(cfg.xlsx_path, read_only=True)
            self.assertEqual(wb.sheetnames, ["booth_metadata_admin", "booth_metadata", "booth_metadata_polling_station"])
            wb.close()

    def test_real_cached_tn_image_if_available(self):
        sample = Path(r"c:\Users\Admin\Desktop\Work\full_booth_offline_pipeline\TN\images\3\S22A3P152.jpg")
        if not sample.exists():
            self.skipTest("Sample TN image not present locally")
        cfg = load_state_config("english", state_abb="TN")
        gray = cv2.imread(str(sample), cv2.IMREAD_GRAYSCALE)
        rec = parse_cropped_merged_page(gray, cfg, ac_hint=3)
        self.assertEqual(rec["part_no"], 152)
        self.assertEqual(rec["location_raw"]["Main Town or Village"], "DHAMANERI")
        self.assertEqual(rec["location_raw"]["PIN Code"], "631302")
        self.assertEqual(rec["total_voters"], 870)

    def test_qa_gate_bilingual_parity_and_script_checks(self):
        cfg = load_state_config("hindi", state_abb="MP")
        rows = [
            {
                "Assembly Constituency": 1,
                "Assembly Constituency Name": "Sheopur",
                "Parliamentary Constituency": 1,
                "Parliamentary Constituency Name": "Morena",
                "Part Number": 1,
                "Date of Publication": "21-02-2026",
                "Main Town or Village": "Khirkhiri",
                "Main Town or Village_hindi": "खिरखिरी",
                "District": "Sheopur",
                "District_hindi": "श्योपुर",
                "PIN Code": "476339",
                "Polling Station Name": "1 - Khirkhiri",
                "Polling Station Name_hindi": "1 - खिरखिरी",
                "Polling Station Address": "Primary School Building Khirkhiri",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 500,
                "Number of Male Voters": 250,
                "Number of Female Voters": 250,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 500,
            },
            {
                "Assembly Constituency": 15,
                "Part Number": 39,
                "Main Village": "Gwalior",
                "Main Village_hindi": "ग्वालियर",
                "District": "Gwalior",
                "District_hindi": "ग्वालियर",
                "PIN Code": "474001",
                "Polling Station Name": "39 - Subhash Nagar",
                "Polling Station Name_hindi": "39 - रामा जी का पुरा",
                "Polling Station Address": "School",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 500,
                "Number of Male Voters": 250,
                "Number of Female Voters": 250,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 500,
            },
            {
                "Assembly Constituency": 21,
                "Part Number": 13,
                "Main Village": "Udai",
                "Main Village_hindi": "उडी",
                "District": "Datia",
                "District_hindi": "दतिया",
                "PIN Code": "475661",
                "Polling Station Name": "13 - ()",
                "Polling Station Name_hindi": "13 - उडੀ",
                "Polling Station Address": "Taluk: Null",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 500,
                "Number of Male Voters": 250,
                "Number of Female Voters": 250,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 500,
            },
        ]
        qa = run_qa_gate(rows, cfg)
        codes = {f["check"] for f in qa["flags"]}
        expected = {
            "BILINGUAL_TRANSLIT_MISMATCH",
            "WRONG_INDIC_SCRIPT",
            "EMPTY_PAREN_VALUE",
            "BILINGUAL_BLANK_MISMATCH",
            "LABEL_LEAK",
        }
        self.assertTrue(expected.issubset(codes), f"Missing flags: {expected - codes}")
        # Row 1 (clean aligned Khirkhiri) should produce 0 flags
        row1_flags = [f for f in qa["flags"] if f["part_no"] == "1"]
        self.assertEqual(row1_flags, [])

    def test_wb_config_budget_tracker_and_digits(self):
        wb = load_state_config("bengali", state_abb="WB")
        wb.english_only_acs = [160]
        wb.devanagari_regional_acs = [22, 23, 24]
        self.assertEqual(wb.state_abb, "WB")
        self.assertTrue(wb.dual_language)
        self.assertEqual(wb.regional_suffix, "_bengali")
        self.assertIn(160, wb.english_only_acs)
        self.assertEqual(wb.devanagari_regional_acs, [22, 23, 24])
        self.assertIn("Subdivision", wb.location_fields)
        self.assertIn("Post Office", wb.location_fields)

        self.assertEqual(normalize_digits("৭০০১৩১ / २०२६"), "700131 / 2026")

        with tempfile.TemporaryDirectory() as tmp:
            bt = BudgetTracker(log_path=Path(tmp) / "usage.csv", max_budget_usd=0.01)
            # 10,000 input + 5,000 output tokens = $0.001 + $0.002 = $0.003 (OK)
            bt.record(1, "clean", 10_000, 5_000)
            self.assertAlmostEqual(bt.total_cost_usd, 0.003, places=6)
            bt.ensure_within_budget()
            # Push over $0.01 limit -> raises BudgetLimitExceeded
            with self.assertRaises(BudgetLimitExceeded):
                bt.record(2, "clean", 50_000, 10_000)
                bt.ensure_within_budget()

        # Verify QA gate treats WB AC 23 (Nepali Devanagari) as expected script in _bengali
        rows_wb = [
            {
                "Assembly Constituency": 23,
                "Assembly Constituency Name": "Darjeeling",
                "Parliamentary Constituency": 4,
                "Parliamentary Constituency Name": "Darjeeling",
                "Part Number": 1,
                "Date of Publication": "21-02-2026",
                "Main Town or Village": "Singalila Forest",
                "Main Town or Village_bengali": "सिंगालिला फरेस्ट",
                "District": "Darjeeling",
                "District_bengali": "दार्जीलिङ्ग",
                "PIN Code": "734201",
                "Polling Station Name": "1 - Sirikhola Primary School",
                "Polling Station Name_bengali": "1 - सिरीखोला प्राथमिक पाठशाला",
                "Polling Station Address": "Sirikhola Primary School, Sirikhola",
                "Polling Station Address_bengali": "सिरीखोला प्राथमिक पाठशाला, सिरीखोला",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 866,
                "Number of Male Voters": 451,
                "Number of Female Voters": 384,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 835,
            },
            {
                "Assembly Constituency": 160,
                "Assembly Constituency Name": "Rashbehari",
                "Parliamentary Constituency": 23,
                "Parliamentary Constituency Name": "Kolkata Dakshin",
                "Part Number": 1,
                "Date of Publication": "21-02-2026",
                "Main Town or Village": "Kolkata Municipal Corporation",
                "Main Town or Village_bengali": "",
                "District": "Kolkata South",
                "District_bengali": "",
                "PIN Code": "700053",
                "Polling Station Name": "1 - Bidyabharati School",
                "Polling Station Name_bengali": "",
                "Polling Station Address": "Bidyabharati School, R-1, New Alipore",
                "Polling Station Address_bengali": "",
                "Voter Serial Number (Starting)": 1,
                "Voter Serial Number (Ending)": 353,
                "Number of Male Voters": 162,
                "Number of Female Voters": 179,
                "Number of Third Gender Voters": 0,
                "Total Number of Voters": 341,
            },
        ]
        qa = run_qa_gate(rows_wb, wb)
        self.assertEqual(qa["flags"], [], f"Unexpected WB QA flags: {qa['flags']}")

        from core.gemini_cleaner import _eroll_param_matches_cover
        self.assertTrue(_eroll_param_matches_cover(
            "GVHSS Kunjathur Western Side North Building",
            "G V H S S Kunjathur (West Part North Building)",
            "", "ml",
        ))
        self.assertFalse(_eroll_param_matches_cover(
            "Govt. Basic Lower Primary School Bambrana (Old Building)",
            "Govt Basic L P School Ujarulvar (South Part)",
            "", "ml",
        ))
        self.assertFalse(_eroll_param_matches_cover(
            "Haripur No 2 Prathamik Vidyalaya",
            "Dhananjoy Junior High School",
            "", "bn",
        ))


if __name__ == "__main__":
    unittest.main()
