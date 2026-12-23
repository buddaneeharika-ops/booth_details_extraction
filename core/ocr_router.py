import os
import re
from typing import Dict, List, Optional

import numpy as np

# Empirical best OCR routing based on workspace benchmarks:
# - indra_ocr: 2x faster than Tesseract on English, 100% table digit recall,
#   and supports Latin + Devanagari + Bengali + Gurmukhi + Gujarati + Oriya +
#   Tamil + Telugu + Kannada + Malayalam via rec.onnx & rec_world.onnx.
# - easyocr / pytesseract: available as configurable fallbacks.
LANGUAGE_OCR_MAP: Dict[str, str] = {
    "en": "indra_ocr",
    "hi": "indra_ocr",
    "mr": "indra_ocr",
    "bn": "indra_ocr",
    "as": "indra_ocr",
    "pa": "indra_ocr",
    "gu": "indra_ocr",
    "or": "indra_ocr",
    "ta": "indra_ocr",
    "te": "indra_ocr",
    "kn": "indra_ocr",
    "ml": "indra_ocr",
}

SCRIPT_UNICODE_RANGES = [
    ("hi", 0x0900, 0x097F),
    ("bn", 0x0980, 0x09FF),
    ("pa", 0x0A00, 0x0A7F),
    ("gu", 0x0A80, 0x0AFF),
    ("or", 0x0B00, 0x0B7F),
    ("ta", 0x0B80, 0x0BFF),
    ("te", 0x0C00, 0x0C7F),
    ("kn", 0x0C80, 0x0CFF),
    ("ml", 0x0D00, 0x0D7F),
]

_EASYOCR_LANG_MAP = {
    "en": ["en"],
    "hi": ["hi", "en"],
    "mr": ["mr", "en"],
    "bn": ["bn", "en"],
    "ta": ["ta", "en"],
    "te": ["te", "en"],
    "kn": ["kn", "en"],
}

_TESS_LANG_MAP = {
    "en": "eng",
    "hi": "hin+eng",
    "pa": "pan+eng",
    "or": "ori+eng",
    "ml": "mal+eng",
    "ta": "tam+eng",
    "kn": "kan+eng",
    "te": "tel+eng",
    "gu": "guj+eng",
    "bn": "ben+eng",
}

_INDRA_INSTANCE = None
_EASYOCR_READERS: Dict[str, object] = {}


def get_indra_ocr():
    global _INDRA_INSTANCE
    if _INDRA_INSTANCE is None:
        import indra_ocr
        threads = int(os.getenv("INDRA_OCR_THREADS", "4"))
        _INDRA_INSTANCE = indra_ocr.load(threads=threads)
    return _INDRA_INSTANCE


def get_easyocr_reader(lang: str):
    key = lang.lower()
    if key not in _EASYOCR_READERS:
        import easyocr
        langs = _EASYOCR_LANG_MAP.get(key, ["en"])
        _EASYOCR_READERS[key] = easyocr.Reader(langs, gpu=False, verbose=False)
    return _EASYOCR_READERS[key]


def detect_script_from_text(text: str) -> str:
    """Detect dominant Indic script or 'en' from extracted text."""
    counts: Dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for lang, start, end in SCRIPT_UNICODE_RANGES:
            if start <= cp <= end:
                counts[lang] = counts.get(lang, 0) + 1
                break
    if not counts:
        return "en"
    best_lang, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_lang if best_cnt >= 5 else "en"


def select_ocr_engine(language: str, engine_override: str = "auto") -> str:
    """Select the best OCR engine for a language unless explicitly overridden."""
    if engine_override and engine_override != "auto":
        return engine_override
    return LANGUAGE_OCR_MAP.get(language.lower(), "indra_ocr")


def _run_indra(gray: np.ndarray) -> List[Dict]:
    conv = get_indra_ocr()
    res = conv.ocr(gray)
    lines = []
    for l in res.lines:
        t = l.text.strip()
        if not t:
            continue
        bx = [int(v) for v in l.box]
        lines.append({
            "text": t,
            "box": bx,
            "cx": (bx[0] + bx[2]) / 2.0,
            "cy": (bx[1] + bx[3]) / 2.0,
        })
    lines.sort(key=lambda x: (x["cy"], x["cx"]))
    return lines


def _run_easyocr(gray: np.ndarray, language: str) -> List[Dict]:
    reader = get_easyocr_reader(language)
    res = reader.readtext(gray)
    lines = []
    for pts, text, _conf in res:
        t = text.strip()
        if not t:
            continue
        xs = [int(p[0]) for p in pts]
        ys = [int(p[1]) for p in pts]
        bx = [min(xs), min(ys), max(xs), max(ys)]
        lines.append({
            "text": t,
            "box": bx,
            "cx": (bx[0] + bx[2]) / 2.0,
            "cy": (bx[1] + bx[3]) / 2.0,
        })
    lines.sort(key=lambda x: (x["cy"], x["cx"]))
    return lines


def _run_tesseract(gray: np.ndarray, language: str) -> List[Dict]:
    import pytesseract
    tess_lang = _TESS_LANG_MAP.get(language.lower(), "eng")
    data = pytesseract.image_to_data(gray, lang=tess_lang, config="--oem 3 --psm 6", output_type=pytesseract.Output.DICT)
    grouped = {}
    for i, raw_w in enumerate(data["text"]):
        w = raw_w.strip()
        if not w:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x1, y1 = data["left"][i], data["top"][i]
        x2, y2 = x1 + data["width"][i], y1 + data["height"][i]
        if key not in grouped:
            grouped[key] = {"words": [], "box": [x1, y1, x2, y2]}
        grouped[key]["words"].append(w)
        b = grouped[key]["box"]
        b[0], b[1], b[2], b[3] = min(b[0], x1), min(b[1], y1), max(b[2], x2), max(b[3], y2)

    lines = []
    for item in grouped.values():
        bx = item["box"]
        lines.append({
            "text": " ".join(item["words"]),
            "box": bx,
            "cx": (bx[0] + bx[2]) / 2.0,
            "cy": (bx[1] + bx[3]) / 2.0,
        })
    lines.sort(key=lambda x: (x["cy"], x["cx"]))
    return lines


def run_ocr(gray: np.ndarray, language: str = "en", engine_override: str = "auto") -> List[Dict]:
    """Run routed OCR engine on grayscale image, falling back cleanly if empty."""
    engine = select_ocr_engine(language, engine_override)
    lines: List[Dict] = []
    if engine == "indra_ocr":
        lines = _run_indra(gray)
    elif engine == "easyocr":
        lines = _run_easyocr(gray, language)
    elif engine == "tesseract":
        lines = _run_tesseract(gray, language)
    else:
        raise ValueError(f"Unsupported OCR engine: {engine}")

    if not lines:
        fallback = "tesseract" if engine != "tesseract" else "indra_ocr"
        try:
            lines = _run_tesseract(gray, language) if fallback == "tesseract" else _run_indra(gray)
        except Exception:
            pass
    return lines


def detect_language_from_image(gray: np.ndarray) -> str:
    """Detect script language from a grayscale page image."""
    lines = _run_indra(gray)
    combined = " ".join(l["text"] for l in lines)
    return detect_script_from_text(combined)
