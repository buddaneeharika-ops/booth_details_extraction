import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config_loader import StateConfig
from .ocr_router import run_ocr

# Bilingual label aliases for Location Box matching across English & regional rolls
LOCATION_LABEL_PATTERNS: Dict[str, str] = {
    "Main Town or Village": r"Main\s*Town|Village|मुख्य\s*ग्राम|मुख्य\s*शहर|ਮੁੱਖ\s*ਪਿੰਡ|പ്രധാന\s*നഗരം|ମୁଖ୍ୟ\s*ଗ୍ରାମ|প্রধান\s*শহর|শহর/গ্রাম|मुख्य\s*शहर\s*वा\s*गाउँ",
    "Main City/Village": r"Main\s*City|Main\s*Town|Village|मुख्य\s*ग्राम|ਮੁੱਖ\s*ਪਿੰਡ|പ്രധാന\s*നഗരം|പ്രധാന\s*ട[ൗെൌ]?[ൺൻ]?|വില്ലേജ്|ടെൺ|ମୁଖ୍ୟ\s*ଗ୍ରାମ|প্রধান\s*শহর",
    "Main Village": r"Main\s*Village|Main\s*Town|Village|मुख्य\s*ग्राम|ग्राम|প্রধান\s*শহর",
    "Ward No.": r"Ward\s*no|वार्ड|ਵਾਰਡ|വാർഡ്|ୱାର୍ଡ|ওয়ার্ড",
    "Ward No": r"Ward\s*no|वार्ड|ਵਾਰਡ|വാർഡ്|ୱାର୍ଡ|ওয়ার্ড",
    "Ward": r"\bWard\b|वार्ड|ওয়ার্ড|ওয়া[র্্ব]?|वाड|വാർഡ്",
    "Post Office": r"Post\s*Office|डाक\s*घर|डाकघर|पोस्ट\s*ऑफिस|ਡਾਕਖਾਨਾ|പോസ്റ്റ്\s*ഓഫീസ്|ഡാക്\s*ഘർ|ডাকঘর|পোস্ট\s*অফিস",
    "Police Station": r"Police\s*Station|थाना|ਪੁਲਿਸ\s*ਥਾਣਾ|പോലീസ്\s*സ്?[റ്റേ]?േഷൻ|ଥାନା|থানা",
    "Panchayat": r"Panchayat|पंचायत|ਪੰਚਾਇਤ|പ[ഞ്ചഞ][ചാ]യത്ത്|പഞ്ചാനത്ത്|പഞ്ചായത്ത്|ପଞ୍ଚାୟତ|গ্রাম\s*পঞ্চায়েত|পঞ্চায়েত|ग्राम\s*पंचायत",
    "Block": r"^Block\b|विकास\s*खण्ड|विकासखण्ड|ब्लाक|ब्लॉक|ਬਲਾਕ|ബ്ലോക്ക്|ବ୍ଲକ|ব্লক|ব্वক|ব্পক|ब्लक",
    "Tehsil/Mandal": r"Tehsil|Mandal|तहसील|मंडल",
    "Tehsil": r"Tehsil|तहसील|ਤਹਿਸੀਲ|ତହସିଲ",
    "Taluk": r"Taluk|Taluka|तालुका|താല[ൂു]ക്ക്",
    "Taluka": r"Taluka|Taluk|താല[ൂു]ക്ക്",
    "Subdivision": r"Sub\s*division|Subdivision|अनुभाग|उपखंड|ଉପଖଣ୍ଡ|মহকুমা|महकुमा",
    "District": r"District|जिला|ज़िला|ਜ਼ਿਲ੍ਹਾ|ജില്ല|ଜିଲ୍ଲା|জেলা|जिल्ला",
    "PIN Code": r"Pin\s*code|पिन\s*कोड|ਪਿੰਨ\s*ਕੋਡ|പിൻ\s*കോഡ്|ପିନ\s*କୋଡ|পিন(?:\s*কোড)?|पिनकोड",
}

ALL_KNOWN_LOC_FIELDS = [
    "Main Town or Village", "Ward", "Post Office", "Police Station",
    "Panchayat", "Block", "Tehsil", "Subdivision", "District", "PIN Code",
]

INDIC_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")

PS_HDR_RE = re.compile(r"3\.\s*Polling\s*station|3\.\s*मतदान\s*केंद्र|3\.\s*ভোট\s*গ্রহ[নণ]|3\.\s*मतदान\s*केन्द्र|3\.\s*വോട്ടെടുപ്പ്\s*കേ[\u0D00-\u0D7F]{1,14}\s*വിവര", re.I)
PS_NAME_LBL_RE = re.compile(r"No\.\s*and\s*Name\s*of\s*Polling\s*Station|मतदान\s*केंद्र\s*की\s*संख्या|പോളിംഗ്\s*സ്റ്റേഷൻ|(?:വോട്ടെ[\u0D00-\u0D7F]*പ്പ്\s*കേ|പോളിംഗ്\s*സ്റ്റേഷ)[\u0D00-\u0D7F]{1,14}\s*(?:നമ്പറും|പേരും)|ভোট\s*[\u0980-\u09ff]{2,6}\s*কেন্[\u0980-\u09ff]{0,6}\s*(?:নং|নাম)|मतदान\s*केन्द्रको\s*नाउँ", re.I)
PS_ADDR_LBL_RE = re.compile(r"Address\s*of\s*Polling\s*Station|मतदान\s*केंद्र\s*का\s*(?:भवन\s*व\s*)?पता|भवन\s*(?:का|व)\s*पता|(?:വോട്ടെ[\u0D00-\u0D7F]*പ്പ്\s*കേ|പോളിംഗ്\s*സ്റ്റേഷ|കേ)[\u0D00-\u0D7F]{1,12}(?:ത്തിന്റെ|ന്റെ|ൻ്റെ|ൻറെ)\s*വിലാസം|ভোট\s*[\u0980-\u09ff]{2,6}\s*কেন্[\u0980-\u09ff]{0,6}\s*ঠিকানা|मतदान\s*केन्द्रको\s*ठेगाना", re.I)
EL_HDR_RE = re.compile(r"4\.\s*NUMBER\s*OF\s*ELECTORS|NUMBER\s*OF\s*ELECTORS|मतदाताओं\s*की\s*संख्या|4\.\s*নির্?ব[বা]চকের\s*সংখ্যা|4\.\s*নি[\u0980-\u09ff]{1,6}চকের|৪\.\s*নি[\u0980-\u09ff]{1,6}চকের|4\.\s*मतदाताको\s*मोठ|4\.\s*വോട്ടർമാരുടെ\s*എ[\u0D00-\u0D7F]{1,6}", re.I)
SIG_FOOTER_RE = re.compile(r"Signature\s*of\s*Electoral|Registration\s*Officer|हस्ताक्षर|নির্বাচক\s*নিবন্ধন\s*আধিকারিক|निर्वाचन\s*पञ्जीकृत|ഇലക്[\u0D00-\u0D7F]{1,8}ൽ\s*രജിസ്", re.I)
DEMOG_HDR_RE = re.compile(r"Serial\s*No\.|Third\s*Gender|Female|Male|Total|पुरुष|महिला|कुल|প্রথম\s*ক্রমিক|পুরুষ|পূরুষ|মহিলা|তৃতীয়\s*লিঙ্গ|মোট|प्रारम्भिक|आर[ंम]भिक|अंतिम|स्त्री|मोठ|ക്രമ\s*നമ്പറിന്റെ|തുടക്കം|അവസാനം|പുരുഷൻ|സ്[\u0D00-\u0D7F]{1,6}|ആകെ", re.I)


def normalize_digits(val: str) -> str:
    return str(val or "").translate(INDIC_DIGIT_TRANS)


def clean_val(val: str) -> str:
    if not val:
        return ""
    val = re.sub(r"^[:\-\s•◦?!।ঃः*‡†]+", "", val.strip())
    val = re.sub(r"[:\-\s•◦।ঃः*‡†]+$", "", val)
    return val.strip()


def detect_adaptive_bands(gray: np.ndarray) -> List[Tuple[str, int, int, int, int]]:
    """
    Detect adaptive horizontal table dividers via OpenCV morphology and construct
    cropped panels (excluding outer margins & page footer) for vertical merging.
    Returns list of (panel_name, x1, y1, x2, y2).
    """
    h, w = gray.shape[:2]

    # Strip noisy outer margins (~2% horizontally, ~1% top, footer ~3% bottom)
    x1 = int(0.015 * w)
    x2 = int(0.985 * w)
    y_top = int(0.01 * h)
    y_hdr_end = int(0.325 * h)
    y_footer = int(0.972 * h)

    # Detect strong horizontal grid rules to adjust the body/demographics cut cleanly
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 6, 80), 1))
    horiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel, iterations=1)
    row_strength = horiz.sum(axis=1) / 255.0

    # Find horizontal rule separating Section 1 from Section 2 (typically 0.22*h..0.34*h).
    # Keeping the cut right above Section 2 avoids slicing top Location Box rows (~0.28*h..0.32*h in WB).
    sec2_cands = np.where(row_strength[int(0.22 * h):int(0.335 * h)] > 0.55 * w)[0]
    if len(sec2_cands) > 0:
        # Look for the rule immediately above Location Box (~0.24*h..0.33*h); pick the first major rule below Section 1 box (~0.235*h+)
        # Actually, Section 1 bottom divider is <= 0.27*h in WB and <= 0.33*h in TN/MP; take last rule in [0.22*h, 0.335*h] ONLY if < 0.28*h or > 0.31*h?
        # Wait: Section 2 header bar has top line (~0.238*h) and bottom line (~0.265*h). Last rule in [0.22..0.33] sits at top of Location box!
        y_hdr_end = max(int(0.22 * h), int(0.22 * h) + int(sec2_cands[-1]) - 6)

    # Find footer horizontal divider near bottom (if present)
    footer_cands = np.where(row_strength[int(0.93 * h):int(0.985 * h)] > 0.55 * w)[0]
    if len(footer_cands) > 0:
        y_footer = int(0.93 * h) + int(footer_cands[-1]) - 4

    # Split into Header panel + Main Body panel (Sections, Location, PS Details, Electors)
    # Keeping Header separate from Body strips empty border whitespace between them.
    return [
        ("HEADER", x1, y_top, x2, y_hdr_end),
        ("BODY", x1, y_hdr_end, x2, max(y_hdr_end + 100, y_footer)),
    ]


def build_cropped_merged_image(
    gray: np.ndarray,
    bands: List[Tuple[str, int, int, int, int]],
    sep_height: int = 24,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Crop panels from gray and stack them vertically with white separator strips,
    returning (merged_gray, coordinate_map) so OCR boxes map back to original (x, y).
    """
    crops = [gray[y1:y2, x1:x2] for (_name, x1, y1, x2, y2) in bands]
    max_w = max(c.shape[1] for c in crops)
    total_h = sum(c.shape[0] for c in crops) + sep_height * (len(crops) - 1)
    merged = np.full((total_h, max_w), 255, dtype=np.uint8)

    coord_map: List[Dict] = []
    cur_y = 0
    for (name, x1, y1, x2, y2), crop in zip(bands, crops):
        ch, cw = crop.shape[:2]
        merged[cur_y:cur_y + ch, 0:cw] = crop
        coord_map.append({
            "panel": name,
            "src_x1": x1,
            "src_y1": y1,
            "src_x2": x2,
            "src_y2": y2,
            "merged_y1": cur_y,
            "merged_y2": cur_y + ch,
        })
        cur_y += ch + sep_height
    return merged, coord_map


def map_merged_lines_to_original(lines: List[Dict], coord_map: List[Dict]) -> List[Dict]:
    """Remap OCR bounding boxes from the merged composite image back to original page coords."""
    remapped = []
    for l in lines:
        m_cy = l["cy"]
        matched_band = None
        for cm in coord_map:
            if cm["merged_y1"] <= m_cy <= cm["merged_y2"]:
                matched_band = cm
                break
        if matched_band is None:
            continue
        dx = matched_band["src_x1"]
        dy = matched_band["src_y1"] - matched_band["merged_y1"]
        bx = l["box"]
        orig_box = [bx[0] + dx, bx[1] + dy, bx[2] + dx, bx[3] + dy]
        remapped.append({
            "text": l["text"],
            "panel": matched_band["panel"],
            "box": orig_box,
            "cx": (orig_box[0] + orig_box[2]) / 2.0,
            "cy": (orig_box[1] + orig_box[3]) / 2.0,
        })
    remapped.sort(key=lambda x: (x["cy"], x["cx"]))
    return remapped


def apply_clahe_upscale(strip_gray: np.ndarray, scale: float = 1.5) -> np.ndarray:
    """Apply CLAHE contrast normalization + bicubic upscale for micro-crop recovery."""
    if strip_gray.size == 0:
        return strip_gray
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(strip_gray)
    nh = max(1, int(enhanced.shape[0] * scale))
    nw = max(1, int(enhanced.shape[1] * scale))
    return cv2.resize(enhanced, (nw, nh), interpolation=cv2.INTER_CUBIC)


_SCRIPT_CHECK_RE = {
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
    "bn": re.compile(r"[\u0980-\u09FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "mr": re.compile(r"[\u0900-\u097F]"),
    "pa": re.compile(r"[\u0A00-\u0A7F]"),
    "or": re.compile(r"[\u0B00-\u0B7F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "gu": re.compile(r"[\u0A80-\u0AFF]"),
}


def _strip_loc_noise(val: str, is_numeric_field: bool, strip_leading_digit: bool = True) -> str:
    val = re.sub(r"^(?:/?\s*വില്ലേജ്\s*|[¹²³\u00b2\u00b3\u00b9*‡†•:\u0903]\s*)+", "", val or "").strip()
    if not is_numeric_field:
        if strip_leading_digit:
            val = re.sub(r"^(?:\d|I)\s+(?=[^\d])", "", val).strip()
        else:
            val = re.sub(r"^I\s+(?=[^\d])", "", val).strip()
    return "" if val in (":", "-", "") else val


def micro_crop_recover_location(
    orig_gray: np.ndarray,
    y_target: float,
    language: str,
    engine_override: str = "auto",
    require_script: Optional[str] = None,
) -> str:
    """
    Re-OCR a ~60x900px Location Box value strip with 3x cubic + white padding first
    (preserving thin anti-aliased Indic strokes), then 2x CLAHE, then 2x Otsu.
    """
    h, w = orig_gray.shape[:2]
    y1 = max(0, int(y_target - 30))
    y2 = min(h, int(y_target + 30))
    x1 = int(0.64 * w)
    x2 = int(0.985 * w)
    if y2 <= y1 or x2 <= x1:
        return ""
    strip = orig_gray[y1:y2, x1:x2]
    script_re = _SCRIPT_CHECK_RE.get((require_script or "").lower())

    def _pad(img: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)

    def _run_crop(proc_img: np.ndarray) -> str:
        lines = run_ocr(_pad(proc_img), language=language, engine_override=engine_override)
        return _strip_loc_noise(clean_val(" ".join(l["text"] for l in lines)), is_numeric_field=False, strip_leading_digit=(language != "hi"))

    up3 = cv2.resize(strip, (max(1, int(strip.shape[1] * 3.0)), max(1, int(strip.shape[0] * 3.0))), interpolation=cv2.INTER_CUBIC)
    val = _run_crop(up3)
    if val and (script_re is None or script_re.search(val)):
        return val

    val_c = _run_crop(apply_clahe_upscale(strip, scale=2.0))
    if val_c and (script_re is None or script_re.search(val_c)):
        return val_c

    upscaled = cv2.resize(strip, (max(1, int(strip.shape[1] * 2.0)), max(1, int(strip.shape[0] * 2.0))), interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    val2 = _run_crop(otsu)
    if val2 and (script_re is None or script_re.search(val2)):
        return val2
    return val or val_c or val2


def extract_demog_from_boxes(num_boxes: List[Dict], el_lines: Optional[List[Dict]] = None) -> Tuple[int, int, int, int, int, int]:
    """Assign Starting Serial, Ending Serial, Male, Female, TG, Total dynamically by header X positions."""
    serial_start, serial_end, male, female, tg, total = 1, 0, 0, 0, 0, 0

    col_x: Dict[str, float] = {}
    if el_lines:
        for l in el_lines:
            t = l["text"].strip()
            if re.search(r"^Starting|प्रारंभिक|आर[ंम]भिक|প্রথম\s*ক্রমিক|प्रारम्भिक|തുടക്കം", t, re.I):
                col_x["start"] = l["cx"]
            elif re.search(r"^Ending|अंतिम|শেষ\s*ক্রমিক|अन्तिम|അവസാനം", t, re.I):
                col_x["end"] = l["cx"]
            elif re.fullmatch(r"Male|पुरुष|পুরুষ|পূরুষ|പുരുഷൻ", t, re.I):
                col_x["male"] = l["cx"]
            elif re.fullmatch(r"Female|महिला|মহিলা|स्त्री|സ്[\u0D00-\u0D7F]{1,6}", t, re.I):
                col_x["female"] = l["cx"]
            elif re.search(r"Third\s*Gender|तृतीय|তৃতীয়\s*লিঙ্গ|तृतीय\s*लिङ्ग|മൂന്നാം|elono|eloo", t, re.I):
                col_x["tg"] = l["cx"]
            elif re.fullmatch(r"Total|कुल|মোট|मोठ|ആകെ", t, re.I):
                col_x["total"] = l["cx"]

    if all(k in col_x for k in ("male", "female", "total")) and num_boxes:
        max_y = max(b["cy"] for b in num_boxes)
        row_boxes = [b for b in num_boxes if abs(b["cy"] - max_y) < 35]
        for b in row_boxes:
            cx = b["cx"]
            val = int(normalize_digits(b["text"]))
            best_col = min(col_x.keys(), key=lambda k: abs(col_x[k] - cx))
            if abs(col_x[best_col] - cx) < 260:
                if best_col == "start":
                    serial_start = val
                elif best_col == "end":
                    serial_end = val
                elif best_col == "male":
                    male = val
                elif best_col == "female":
                    female = val
                elif best_col == "tg":
                    tg = val
                elif best_col == "total":
                    total = val
    else:
        for b in num_boxes:
            cx = b["cx"]
            val = int(normalize_digits(b["text"]))
            if 100 <= cx < 330:
                serial_start = val
            elif 330 <= cx < 650:
                serial_end = val
            elif 650 <= cx < 1050:
                male = val
            elif 1050 <= cx < 1500:
                female = val
            elif 1500 <= cx < 1950:
                tg = val
            elif 1950 <= cx < 2450:
                total = val

    return serial_start, serial_end, male, female, tg, total


def extract_ps_from_lines(ps_lines: List[Dict], w: int, part_no: int) -> Tuple[str, str, str, int]:
    ps_left = [l for l in ps_lines if l["cx"] < 0.48 * w]
    ps_right = [l for l in ps_lines if l["cx"] >= 0.48 * w]

    name_parts, addr_parts = [], []
    is_name, is_addr = False, False
    for l in ps_left:
        t = l["text"]
        if PS_NAME_LBL_RE.search(t):
            is_name, is_addr = True, False
            continue
        if PS_ADDR_LBL_RE.search(t):
            is_name, is_addr = False, True
            continue
        if is_name:
            # Drop stray isolated left-margin table cell index (e.g. '1' at cx < 0.045*w next to '1 - School')
            if re.fullmatch(r"\d{1,4}", normalize_digits(t.strip())) and l["cx"] < 0.045 * w:
                continue
            if not re.search(r"\(Male/Female/General\)|শ্রেণী|श्रेणी", t, re.I):
                name_parts.append(t)
        elif is_addr:
            if len(t.strip()) <= 2 and l["cx"] < 0.032 * w:
                continue
            addr_parts.append(t)

    ps_name = re.sub(r",\s*,", ",", " ".join(name_parts).strip())
    ps_address = re.sub(r",\s*,", ",", " ".join(addr_parts).strip())
    if ps_name and not re.match(rf"^{part_no}\s*[-–]\s*", normalize_digits(ps_name)):
        ps_name = f"{part_no} - {re.sub(r'^\d+\s*[-–]\s*', '', normalize_digits(ps_name))}"

    special_status = "General"
    aux_booths = 0
    for l in ps_right:
        t = normalize_digits(l["text"]).strip()
        if re.fullmatch(r"General|Male|Female|Rural|Urban|सामान्य|সাধারণ|গ্রামী[ণন]|শহরাঞ্[চছ]?ল|गाउँ|गार्उँ|गाँउ|शहरी|ജനറൽ", t, re.I) and l["cx"] > 0.65 * w:
            low = t.lower()
            if re.match(r"গ্রামী|गाउँ|गार्उँ|गाँउ", low):
                special_status = "Rural"
            elif re.match(r"শহরাঞ্|शहरी", low):
                special_status = "Urban"
            elif low in ("সাধারণ", "सामान्य", "ജനറൽ"):
                special_status = "General"
            else:
                special_status = t.capitalize() if t.isascii() else t
        elif re.fullmatch(r"\d+", t):
            aux_booths = int(t)
    return ps_name, ps_address, special_status, aux_booths


def extract_location_box_from_lines(
    loc_lines: List[Dict],
    orig_gray: np.ndarray,
    cfg: StateConfig,
    body_top_y: float,
    detected_lang: str,
) -> Dict[str, str]:
    """Extract Location Box fields from OCR lines using adaptive row grid and micro-crop recovery."""
    h, w = orig_gray.shape[:2]
    step_y = max(36.0, (49.0 / 3509.0) * h)
    anchors: Dict[str, float] = {}
    anchor_xs: Dict[str, float] = {}

    has_extra_phys_rows = any(
        re.search(LOCATION_LABEL_PATTERNS[f], lbl["text"], re.I)
        for f in ("Post Office", "Tehsil")
        for lbl in loc_lines
        if not lbl["text"].lstrip().startswith((":", "•", "◦"))
    )
    has_ward_lbl = any(
        re.search(LOCATION_LABEL_PATTERNS["Ward No"], lbl["text"], re.I)
        for lbl in loc_lines
        if not lbl["text"].lstrip().startswith((":", "•", "◦"))
    )
    if cfg.state_abb != "RJ" and has_extra_phys_rows and set(cfg.location_fields).issubset(ALL_KNOWN_LOC_FIELDS):
        grid_fields = ALL_KNOWN_LOC_FIELDS
    elif cfg.state_abb == "KL" and not has_ward_lbl:
        grid_fields = [f for f in cfg.location_fields if f not in ("Ward No", "Ward No.")]
    else:
        grid_fields = cfg.location_fields

    grid_anchors: Dict[str, float] = {}
    base_ys: List[float] = []
    for idx, field_name in enumerate(grid_fields):
        pat = LOCATION_LABEL_PATTERNS.get(field_name, re.escape(field_name))
        matched = sorted(
            [lbl for lbl in loc_lines if re.search(pat, lbl["text"], re.I) and not lbl["text"].lstrip().startswith((":", "•", "◦"))],
            key=lambda x: x["cx"],
        )
        if matched:
            grid_anchors[field_name] = matched[0]["cy"]
            if field_name in cfg.location_fields:
                anchors[field_name] = matched[0]["cy"]
                anchor_xs[field_name] = matched[0]["cx"]
            base_ys.append(matched[0]["cy"] - idx * step_y)

    if len(grid_anchors) >= 2:
        matched_pairs = sorted((grid_fields.index(k), cy) for k, cy in grid_anchors.items())
        diffs = [(c2 - c1) / (i2 - i1) for (i1, c1), (i2, c2) in zip(matched_pairs, matched_pairs[1:]) if i2 > i1]
        if diffs:
            med_step = sorted(diffs)[len(diffs) // 2]
            if 28.0 <= med_step <= 80.0:
                step_y = med_step
        base_ys = [grid_anchors[k] - grid_fields.index(k) * step_y for k in grid_anchors]

    y_base = sorted(base_ys)[len(base_ys) // 2] if base_ys else (max(body_top_y + 20, 0.30 * h))
    med_lbl_x = sorted(anchor_xs.values())[len(anchor_xs) // 2] if anchor_xs else (0.44 * w)

    loc_data: Dict[str, str] = {}
    for field_name in cfg.location_fields:
        if field_name not in grid_fields:
            loc_data[field_name] = ""
            continue
        phys_idx = grid_fields.index(field_name)
        y_target = anchors.get(field_name, y_base + phys_idx * step_y)
        lbl_x = anchor_xs.get(field_name, med_lbl_x)
        cands = sorted(
            [v for v in loc_lines if abs(v["cy"] - y_target) < 0.45 * step_y and v["cx"] > lbl_x + 0.048 * w],
            key=lambda x: x["cx"],
        )
        is_pin_or_ward = field_name.lower().replace(".", "").strip() in ("pin code", "pincode", "ward", "ward no", "ward no.")
        keep_leading_num = (cfg.language == "hi" or cfg.state_abb == "RJ")
        val = _strip_loc_noise(clean_val(" ".join(c["text"] for c in cands)), is_numeric_field=is_pin_or_ward, strip_leading_digit=not keep_leading_num)
        if not val and not is_pin_or_ward:
            same_y = sorted(
                [v for v in loc_lines if abs(v["cy"] - y_target) < 0.45 * step_y and v["cx"] > 0.65 * w],
                key=lambda x: x["cx"],
            )
            val = _strip_loc_noise(clean_val(" ".join(c["text"] for c in same_y)), is_numeric_field=False, strip_leading_digit=not keep_leading_num)
        if not is_pin_or_ward and val:
            if len(val) == 1 and val.isdigit():
                val = ""
            elif any(re.search(LOCATION_LABEL_PATTERNS[f], val, re.I) for f in LOCATION_LABEL_PATTERNS):
                val = ""
        if is_pin_or_ward and val:
            val = normalize_digits(val)
        if field_name.lower().replace(".", "").strip() in ("pin code", "pincode") and val:
            m_pin = re.search(r"\b(\d{6})\b", val)
            if m_pin:
                val = m_pin.group(1)
            elif not re.search(r"\d{5,6}", re.sub(r"\s+", "", val)):
                val = ""
        if not val and field_name.lower().replace(".", "").strip() in ("pin code", "pincode"):
            same_row = [v for v in loc_lines if abs(v["cy"] - y_target) < 0.46 * step_y]
            for sv in same_row:
                m_pin = re.search(r"\b(\d{6})\b", normalize_digits(sv["text"]))
                if m_pin:
                    val = m_pin.group(1)
                    break
        if field_name.lower().replace(".", "").strip() in ("pin code", "pincode") and val:
            val_ns = re.sub(r"\s+", "", val)
            if re.fullmatch(r"\d{6}", val_ns):
                val = val_ns
        is_pin_or_ward = field_name.lower().replace(".", "").strip() in ("pin code", "pincode", "ward", "ward no", "ward no.")
        allow_ascii_po = (cfg.state_abb == "RJ" and field_name == "Post Office" and bool(val) and val.isascii() and len(val) >= 3)
        eff_req_script = detected_lang if (detected_lang in _SCRIPT_CHECK_RE and not is_pin_or_ward and not allow_ascii_po) else None
        script_re = _SCRIPT_CHECK_RE.get(eff_req_script) if eff_req_script else None
        is_ward_col = "ward" in field_name.lower()
        needs_loc_retry = (
            (not val and field_name in cfg.mandatory_location_fields)
            or (script_re is not None and bool(val) and not script_re.search(val))
            or (bool(val) and bool(re.search(r"[\uac00-\ud7af\u1100-\u11ff]|(?:^|\s)[\u0981-\u0983\u09be-\u09d7\u09cd]", val)))
            or (is_ward_col and bool(val) and val in ("0", "00", "000"))
        )
        if needs_loc_retry:
            rec_val = micro_crop_recover_location(orig_gray, y_target, cfg.language, cfg.ocr_engine, require_script=eff_req_script)
            if is_pin_or_ward and rec_val:
                rec_val = normalize_digits(rec_val)
                if not is_ward_col:
                    m_pin = re.search(r"\b(\d{6})\b", rec_val)
                    rec_val = m_pin.group(1) if m_pin else (rec_val if re.search(r"\d{5,6}", rec_val) else "")
                elif rec_val in ("0", "00", "000"):
                    rec_val = ""
            if rec_val and (script_re is None or script_re.search(rec_val)):
                val = rec_val
            elif not val:
                val = rec_val
        if cfg.state_abb == "RJ" and not is_pin_or_ward and val and re.fullmatch(r"\d{1,3}", val):
            en_val = micro_crop_recover_location(orig_gray, y_target, "en", cfg.ocr_engine, require_script=None)
            if en_val and re.search(r"[A-Za-z]", en_val):
                val = en_val
        loc_data[field_name] = val
    return loc_data


def parse_cropped_merged_page(
    orig_gray: np.ndarray,
    cfg: StateConfig,
    ac_hint: int = 0,
    part_hint: int = 0,
    save_debug_path: Optional[str] = None,
) -> Dict:
    """
    Crop adaptive panels, merge vertically, run single-pass OCR, map coords back,
    isolate zones, apply 50px location grid + CLAHE micro-crop recovery.
    """
    h, w = orig_gray.shape[:2]
    bands = detect_adaptive_bands(orig_gray)
    merged_gray, coord_map = build_cropped_merged_image(orig_gray, bands)
    if save_debug_path:
        cv2.imwrite(save_debug_path, merged_gray)

    raw_lines = run_ocr(merged_gray, language=cfg.language, engine_override=cfg.ocr_engine)
    lines = map_merged_lines_to_original(raw_lines, coord_map)

    # Auto-detect page script per page when regional state has mixed-script ACs (e.g. WB Bengali / Nepali / English)
    all_page_text = " ".join(l["text"] for l in lines)
    from .ocr_router import detect_script_from_text
    detected_lang = detect_script_from_text(all_page_text)

    footer_y = float(bands[-1][4])
    body_top_y = float(bands[1][2]) if len(bands) > 1 else 0.28 * h

    # 1. HEADER
    hdr_lines = [l for l in lines if l["panel"] == "HEADER" or l["cy"] < body_top_y + 10]
    ac_no, ac_name, part_no = ac_hint, "", part_hint
    pc_no, pc_name = 0, ""
    rev_year, qual_date, pub_date = "", "", ""
    rev_type = ""
    roll_id = ""

    for i, l in enumerate(hdr_lines):
        t = l["text"]
        t_num = normalize_digits(t)
        # Check Parliamentary Constituency FIRST (its label often contains 'Assembly Constituency')
        if re.search(r"Parliamentary\s*Constituency|लोक\s*सभा|लोकसभा|संसदीय\s*निर्वाचन\s*क्षेत्र|जिसमें\s*विधान\s*सभा|লোকসভা\s*নির্বাচনক্ষেত্রের|ലോകസഭാ\s*മണ്ഡലത്തിന്റെ", t, re.I):
            m = re.search(r"(\d+)\s*[-–]\s*(.*)", t_num)
            if m:
                pc_no = int(m.group(1))
                pc_name = clean_val(m.group(2))
                if not pc_name and i + 1 < len(hdr_lines):
                    nxt = clean_val(hdr_lines[i + 1]["text"])
                    if not re.match(r"^(?:1\.|Details|সংশোধনের|पुन|പട്ടിക)", nxt, re.I):
                        pc_name = nxt
        elif re.search(r"Assembly\s*Constituency|विधान\s*सभा|विधानसभा|বিধানসভা\s*নির্বাচনক্ষেত্রের\s*নং|നിയമസഭാ\s*നിയോജകമണ്ഡലത്തിന്റെ", t, re.I):
            m = re.search(r"(\d+)\s*[-–]\s*(.*)", t_num)
            if m and (ac_hint <= 0 or int(m.group(1)) == ac_hint):
                ac_no = int(m.group(1))
                ac_name = clean_val(m.group(2))
                if not ac_name and i + 1 < len(hdr_lines):
                    nxt = clean_val(hdr_lines[i + 1]["text"])
                    if not re.search(r"Parliamentary|Part\s*No|लोक|লোক|ലോകസഭാ|ഭാഗം", nxt, re.I):
                        ac_name = nxt
        elif re.search(r"Part\s*No\.?|भाग\s*संख्या|অংশ\s*নং|ഭാഗം\s*നമ്പർ", t, re.I):
            m = re.search(r"(\d+)", t_num)
            if m and part_hint <= 0:
                part_no = int(m.group(1))
        elif re.search(r"Year\s*of\s*Revision|पुनरीक्षण\s*का\s*वर्ष|সংশোধনের\s*বছর|പട്ടികപുതുക്കൽ\s*വർഷം", t, re.I):
            for l2 in hdr_lines:
                d_txt = normalize_digits(l2["text"])
                if l2["cx"] < 0.48 * w and abs(l2["cy"] - l["cy"]) < 28 and re.search(r"\b(?:19|20)\d{2}\b", d_txt):
                    rev_year = re.search(r"\b(?:19|20)\d{2}\b", d_txt).group(0)
        elif re.search(r"Qualifying\s*Date|अर्हता\s*तिथि|ভিত্তি\s*তারিখ|योग्यता\s*मिति|യോഗ്യതാ\s*നിർണ്ണയ", t, re.I):
            for l2 in hdr_lines:
                d_txt = normalize_digits(l2["text"])
                if l2["cx"] < 0.48 * w and abs(l2["cy"] - l["cy"]) < 28 and re.search(r"\d{2}-\d{2}-\d{4}", d_txt):
                    qual_date = re.search(r"\d{2}-\d{2}-\d{4}", d_txt).group(0)
        elif re.search(r"Type\s*of\s*Revision|पुनरीक्षण\s*का\s*स्वरूप|সংশোধনের\s*প্রকৃতি|पुन[:ः]?\s*निरी?र?क्षण\s*पद्धति|പട്ടികപുതുക്കലിന്റെ\s*സ്വഭാവം", t, re.I):
            vals = [normalize_digits(l2["text"]) for l2 in hdr_lines if abs(l2["cy"] - l["cy"]) < 28 and 0.16 * w < l2["cx"] < 0.45 * w and l2["text"] != t]
            raw_rt = " ".join(vals).strip()
            yr_m = re.search(r"\b(?:19|20)\d{2}\b", raw_rt)
            yr_lbl = yr_m.group(0) if yr_m else (rev_year or "")
            if "Continuous" in raw_rt or "ধারাবাহিক" in raw_rt or "धारावाहिक" in raw_rt:
                rev_type = f"Continuous Updation {yr_lbl}".strip()
            elif "Special Intensive" in raw_rt or "বিশেষ নিবিড়" in raw_rt or "विशेष गहन" in raw_rt or "പരിഷ്ക്കരണം" in raw_rt:
                rev_type = f"Special Intensive Revision {yr_lbl}".strip()
            elif raw_rt:
                rev_type = raw_rt
        elif re.search(r"Date\s*of\s*Publication|Date\s*of\s*Updation|प्रकाशन\s*की\s*तिथि|প্রকাশনার\s*তারিখ|प्रका[शस][नण]\s*मिति|പ്രസിദ്ധീകരിച്ച\s*തീയതി", t, re.I):
            for l2 in hdr_lines:
                d_txt = normalize_digits(l2["text"])
                if l2["cx"] < 0.48 * w and abs(l2["cy"] - l["cy"]) < 28 and re.search(r"\d{2}-\d{2}-\d{4}", d_txt):
                    pub_date = re.search(r"\d{2}-\d{2}-\d{4}", d_txt).group(0)

    roll_parts = [
        l["text"] for l in hdr_lines
        if l["cx"] > 0.40 * w and any(k in l["text"] for k in [
            "Supplementary", "Special Intensive", "Final Electoral Roll", "integrated", "updated till",
            "विशेष", "अनुपूरक", "বিশেষ নিবিড়", "সংশোধিত নির্বাচক তালিকা", "अद्यावधिक गरिएको", "अन्तिम मतदाता सूची",
            "പ്രത്യേക തീവ്ര", "അന്തിമ വോട്ടർ പട്ടിക",
        ])
    ]
    if roll_parts:
        raw_roll = re.sub(r"List\s*[-—–]+\s*1", "List-1", normalize_digits(" ".join(roll_parts)))
        if not raw_roll.isascii() and pub_date:
            if "അന്തിമ വോട്ടർ പട്ടിക" in raw_roll or "പ്രത്യേക തീവ്ര" in raw_roll:
                roll_id = "Final Electoral Roll containing the Draft Roll of Special Intensive Revision of 2026 integrated with Additions, Deletions and Corrections"
            elif "Continuous" in rev_type or "06-04" in pub_date or "09-04" in pub_date or "অবধি" in raw_roll or "अद्यावधिक" in raw_roll:
                roll_id = f"Final Electoral Roll of Special Intensive Revision 2026 along with the electoral roll updated till {pub_date}"
            elif "समस्त पूरकों को समेकित" in raw_roll or "मूल नामावली" in raw_roll:
                roll_id = "Integrated Final Electoral Roll of Special Intensive Revision 2026 (incorporating all supplements)"
            else:
                roll_id = raw_roll
        else:
            roll_id = raw_roll
    else:
        roll_id = ""

    # 3. DYNAMIC SECTION 3 & 4 HEADERS FIRST (so Location Box & Sections NEVER cross into Section 3!)
    ps_headers = [l for l in lines if PS_HDR_RE.search(normalize_digits(l["text"]))]
    ps_header_y = ps_headers[0]["cy"] if ps_headers else None
    if ps_header_y is None:
        ps_sub = [l for l in lines if PS_NAME_LBL_RE.search(l["text"])]
        if ps_sub:
            ps_header_y = ps_sub[0]["cy"] - 0.03 * h

    el_headers = [l for l in lines if EL_HDR_RE.search(normalize_digits(l["text"]))]
    if el_headers:
        el_header_y = el_headers[0]["cy"]
        has_el_zone = True
    else:
        # Fallback if Section 4 header had OCR typos: locate demographics table labels below Section 3
        demog_min_y = (ps_header_y + 0.04 * h) if ps_header_y else (0.58 * h)
        demog_lbls = [
            l for l in lines
            if l["cy"] > demog_min_y and l["cy"] < footer_y - 0.03 * h
            and re.search(r"Serial\s*No|Starting|প্রথম\s*ক্রমিক|শেষ\s*ক্রমিক|प्रारम्भिक|अन्तिम", l["text"], re.I)
        ]
        if demog_lbls:
            el_header_y = demog_lbls[0]["cy"] - 0.028 * h
            has_el_zone = True
        else:
            el_header_y = footer_y
            has_el_zone = False

    sec2_end_y = min(ps_header_y, footer_y) if ps_header_y else (0.56 * h)
    # 2. LOCATION BOX (between Section 2 top and ps_header_y, right column cx >= 0.40*w)
    loc_lines = [l for l in lines if body_top_y - 20 <= l["cy"] < sec2_end_y - 5 and l["cx"] >= 0.40 * w]

    loc_data = extract_location_box_from_lines(loc_lines, orig_gray, cfg, body_top_y, detected_lang)

    # 4. SECTIONS/WARDS (left column between Section 2 top and min(ps_header_y, footer_y))
    sec_end_y = min(ps_header_y, footer_y) if ps_header_y else footer_y
    sec_lines = [
        l for l in lines
        if body_top_y - 24 <= l["cy"] < sec_end_y
        and l["cx"] < 0.42 * w
        and not (len(l["text"].strip()) <= 2 and l["cx"] < 0.032 * w)
    ]
    sec_texts: List[str] = []
    sec_subhdr_y = body_top_y + 20
    passed_sec_hdr = False
    for l in sec_lines:
        t = l["text"].strip()
        if re.search(r"No\.\s*and\s*name|sections\s*in|Section\s*Number\s*and\s*Name|2\.\s*Details|अनुभागों\s*की\s*संख्या|2\.\s*भाग|2\.\s*অংশ|অংশের\s*ভাগ\s*নং|2\.\s*भाग\s*तथा|भागमा\s*खण्ड|2\.\s*ഭാഗത്തിന്റെയും|പാർട്ടിൽ\s*ഉൾപ്പെ|പ്രദേശത്തിന്റെ\s*നമ്പറും|നമ്പറും\s*പേരും", normalize_digits(t), re.I):
            sec_subhdr_y = max(sec_subhdr_y, l["cy"])
            passed_sec_hdr = True
            continue
        if re.match(r"^\d+\s*[-–.:]", normalize_digits(t)):
            sec_texts.append(normalize_digits(t))
        elif sec_texts:
            sec_texts[-1] += " " + t
        elif passed_sec_hdr and t and not t.startswith("-"):
            sec_texts.append(normalize_digits(t))
    if not sec_texts or any("alajono" in s or s.startswith("-") for s in sec_texts):
        sy1 = max(0, int(sec_subhdr_y + 16))
        sy2 = min(h, int(min(sec_end_y - 6, sy1 + int(0.18 * h))))
        if sy2 > sy1 + 20:
            s_enh = apply_clahe_upscale(orig_gray[sy1:sy2, 0:int(0.41 * w)], scale=1.5)
            s_rec = []
            for sl in run_ocr(s_enh, language=cfg.language, engine_override=cfg.ocr_engine):
                st = sl["text"].strip()
                if not st or re.search(r"No\.\s*and\s*name|പാർട്ടിൽ\s*ഉൾപ്പെ|অংশের\s*ভাগ", st, re.I):
                    continue
                if re.match(r"^\d+\s*[-–.:]", normalize_digits(st)) or not s_rec:
                    s_rec.append(normalize_digits(st))
                else:
                    s_rec[-1] += " " + st
            if s_rec:
                sec_texts = s_rec

    # 5. POLLING STATION DETAILS
    ps_name, ps_address, special_status, aux_booths = "", "", "General", 0
    if ps_header_y is not None and ps_header_y < footer_y:
        ps_lines = [l for l in lines if ps_header_y <= l["cy"] < el_header_y]
        ps_name, ps_address, special_status, aux_booths = extract_ps_from_lines(ps_lines, w, part_no)

    # 6. DEMOGRAPHICS
    serial_start, serial_end, male, female, tg, total = 1, 0, 0, 0, 0, 0
    if has_el_zone:
        el_lines = [l for l in lines if el_header_y <= l["cy"] < footer_y]
        num_boxes = [l for l in el_lines if re.fullmatch(r"\d+", normalize_digits(l["text"])) and l["cy"] > el_header_y + 0.01 * h]
        if num_boxes:
            serial_start, serial_end, male, female, tg, total = extract_demog_from_boxes(num_boxes, el_lines=el_lines)
        if total > 0 and (male + female + tg != total):
            y1 = max(0, int(el_header_y - 20))
            y2 = min(h, int(footer_y + 10))
            if y2 > y1:
                enhanced = apply_clahe_upscale(orig_gray[y1:y2, 0:w], scale=2.0)
                r_lines = run_ocr(enhanced, language=cfg.language, engine_override=cfg.ocr_engine)
                r_hdr_y = next((l["cy"] for l in r_lines if DEMOG_HDR_RE.search(l["text"])), 0.0)
                r_nums = [l for l in r_lines if re.fullmatch(r"\d+", normalize_digits(l["text"])) and l["cy"] > r_hdr_y]
                if r_nums:
                    rs1, rs2, rm, rf, rtg, rt = extract_demog_from_boxes(r_nums, el_lines=r_lines)
                    if rt > 0 and (rm + rf + rtg == rt):
                        serial_start, serial_end, male, female, tg, total = rs1, rs2, rm, rf, rtg, rt

    need_demog = (total == 0 or male == 0 or female == 0 or serial_end in (0, 1, 2) or (male + female + tg != total))
    return {
        "detected_lang": detected_lang,
        "pc_no": pc_no,
        "pc_name": pc_name,
        "ac_no": ac_no,
        "ac_name": ac_name,
        "part_no": part_no,
        "year_of_revision": rev_year,
        "qualifying_date": qual_date,
        "type_of_revision": rev_type,
        "date_of_publication": pub_date,
        "identification_of_roll": roll_id,
        "sections_raw": sec_texts,
        "location_raw": loc_data,
        "ps_name_raw": ps_name,
        "ps_address_raw": ps_address,
        "special_status": special_status,
        "auxiliary_booths": aux_booths,
        "serial_start": serial_start,
        "serial_end": serial_end,
        "male_voters": male,
        "female_voters": female,
        "third_gender_voters": tg,
        "total_voters": total,
        "needs_page2": (need_demog or not ps_address or not ps_name),
    }
