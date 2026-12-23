import csv
import importlib
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
except ImportError:
    sanscript = None
    transliterate = None

from .config_loader import StateConfig
from .layout_parser import normalize_digits
from .ocr_router import SCRIPT_UNICODE_RANGES

_LEAK_TOKENS = {"AREA", "WARD", "SECTION", "PART", "NO."}
_NOISE_PREFIX_RE = re.compile(r"^(\d+[\s\-–]+|[¹²³\u00b2\u00b3\u00b9?◦•!]+|[¹²³\u00b2\u00b3\u00b9I]\s+(?=[^\d]))")
_RJ_CHAK_RE = re.compile(
    r"^\d{1,5}(?:[./,\-\s]+\d{1,3})*[A-Za-z]?(?:[\s.\-]+)"
    r"(?:[A-Za-z]{1,5}\d*\b|(?:[A-Z]\.\s*){1,4}\b|Chak\b|Chotti\b|Chhoti\b|Badi\b|Bari\b|Barani\b|Sarkari\b|Head\b|Joiyanwali\b|Rural\b|Abadi\b|Rd\b|Road\b)"
)
_EXPECTED_SCRIPT_RE = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "mr": re.compile(r"[\u0900-\u097F]"),
    "bn": re.compile(r"[\u0980-\u09FF]"),
    "as": re.compile(r"[\u0980-\u09FF]"),
    "pa": re.compile(r"[\u0A00-\u0A7F]"),
    "or": re.compile(r"[\u0B00-\u0B7F]"),
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "gu": re.compile(r"[\u0A80-\u0AFF]"),
}
_EMPTY_PAREN_RE = re.compile(r"\(\s*\)")
_LABEL_LEAK_RE = re.compile(
    r"(^(\d+\s*[-–.]\s*)?(number of voters|details of the polling station|details of divisions|details of grama panchayat|taluk:\s*null)$|ਮੁਖਪਿੰਡ/|mukhpind/)",
    re.I,
)
_BOOTH_PREFIX_RE = re.compile(r"^\d+\s*[-–.]\s*")

_LANG_TO_SANSCRIPT = (
    {
        "hi": sanscript.DEVANAGARI,
        "mr": sanscript.DEVANAGARI,
        "bn": sanscript.BENGALI,
        "as": sanscript.BENGALI,
        "pa": sanscript.GURMUKHI,
        "gu": sanscript.GUJARATI,
        "or": sanscript.ORIYA,
        "ta": sanscript.TAMIL,
        "te": sanscript.TELUGU,
        "kn": sanscript.KANNADA,
        "ml": sanscript.MALAYALAM,
    }
    if sanscript is not None
    else {}
)

_PHONETIC_SUBS = (
    ("government", "govt"), ("higher secondary", "school"), ("high school", "school"),
    ("hayar sekendari", "school"), ("sekendari", "school"), ("sekmdari", "school"),
    ("prathmik", "primary"), ("praimari", "primary"),
    ("madhyamik", "middle"), ("vidyalaya", "school"), ("bidyalaya", "school"), ("shala", "school"),
    ("kku", "school"), ("kkul", "school"), ("skul", "school"),
    ("north", "uttar"), ("south", "dakshin"), ("east", "purv"), ("west", "pashchim"),
    ("city", "shahar"), ("cantt", "cant"), ("ct", "cant"),
    ("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("bh", "b"),
    ("dh", "d"), ("th", "t"), ("jh", "j"), ("w", "v"), ("v", "b"), ("x", "ks"),
    ("ee", "i"), ("oo", "u"), ("au", "o"), ("ai", "e"),
)


def _has_indic_unicode(val: str) -> bool:
    for ch in val:
        cp = ord(ch)
        if any(start <= cp <= end for _l, start, end in SCRIPT_UNICODE_RANGES):
            return True
    return False


def _find_wrong_indic_lang(val: str, expected_lang: str) -> Optional[str]:
    """Return script code if val contains an Indic character outside expected_lang."""
    exp = (expected_lang or "").lower()
    exp_pair = {"hi", "mr"} if exp in ("hi", "mr") else ({"bn", "as"} if exp in ("bn", "as") else {exp})
    for ch in val:
        cp = ord(ch)
        for lang_code, start, end in SCRIPT_UNICODE_RANGES:
            if start <= cp <= end and lang_code not in exp_pair:
                return lang_code
    return None


def _has_non_state_foreign_script(val: str, expected_lang: str) -> bool:
    """Catch Cyrillic, Hebrew, Arabic, or unexpected non-ASCII chars in regional columns."""
    exp_re = _EXPECTED_SCRIPT_RE.get((expected_lang or "").lower())
    for ch in val:
        cp = ord(ch)
        if cp <= 127 or cp in (0x200C, 0x200D):
            continue
        if exp_re is not None and exp_re.match(ch):
            continue
        return True
    return False


def _phonetic_skeleton(text: str) -> str:
    """Reduce Latin text (or ITRANS transliteration) to a coarse phonetic consonant key."""
    s = _BOOTH_PREFIX_RE.sub("", text.strip()).lower()
    for a, b in _PHONETIC_SUBS:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]", "", s)
    s = re.sub(r"[aeiouyh]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def _bilingual_pair_flags(row: Dict, ac: str, part: str, suf: str, lang: str) -> List[Dict]:
    """Check <col> vs <col><suf> pairs for blanks, wrong Indic script, and transliteration drift."""
    out: List[Dict] = []
    scheme = _LANG_TO_SANSCRIPT.get((lang or "").lower())
    checked = set()
    for nat_col in list(row.keys()):
        if not nat_col.endswith(suf):
            continue
        base_col = nat_col[:-len(suf)]
        en_col = base_col
        if en_col not in row:
            # Handle 'Parliamentary Constituency' + suf vs 'Parliamentary Constituency Name'
            alt = f"{base_col} Name"
            if alt in row:
                en_col = alt
            else:
                continue
        if (en_col, nat_col) in checked:
            continue
        checked.add((en_col, nat_col))

        en_val = str(row.get(en_col) or "").strip()
        nat_val = str(row.get(nat_col) or "").strip()

        if _find_wrong_indic_lang(nat_val, lang) if nat_val else None:
            wrong_lang = _find_wrong_indic_lang(nat_val, lang)
            out.append({
                "ac_no": ac, "part_no": part, "check": "WRONG_INDIC_SCRIPT",
                "detail": f"{nat_col} has '{wrong_lang}' script in {nat_val[:40]!r}",
            })
        else:
            wrong_lang = None
        if nat_val and not wrong_lang and _has_non_state_foreign_script(nat_val, lang):
            out.append({
                "ac_no": ac, "part_no": part, "check": "FOREIGN_SCRIPT_REGIONAL",
                "detail": f"{nat_col} has foreign/non-ASCII script in {nat_val[:40]!r}",
            })

        en_core = _BOOTH_PREFIX_RE.sub("", en_val).strip()
        nat_core = _BOOTH_PREFIX_RE.sub("", nat_val).strip()
        en_effective = _EMPTY_PAREN_RE.sub("", en_core).strip()
        nat_effective = _EMPTY_PAREN_RE.sub("", nat_core).strip()
        if (not en_effective and nat_effective) or (en_effective and not nat_effective):
            out.append({
                "ac_no": ac, "part_no": part, "check": "BILINGUAL_BLANK_MISMATCH",
                "detail": f"{en_col}={en_val[:30]!r} vs {nat_col}={nat_val[:30]!r}",
            })
            continue

        if en_core and nat_core and transliterate is not None and scheme is not None and not wrong_lang:
            # Skip cross-script phonetic comparison on long multi-word addresses where semantics dominate
            if "Address" in en_col or "Sections" in en_col:
                continue
            try:
                it = transliterate(nat_core, scheme, sanscript.ITRANS)
            except Exception:
                continue
            s_en = _phonetic_skeleton(en_core)
            s_nat = _phonetic_skeleton(it)
            if len(s_en) >= 4 and len(s_nat) >= 4:
                sim = SequenceMatcher(None, s_en, s_nat).ratio()
                d_en = [d for d in re.findall(r"\d+", en_core) if int(d) < 500]
                d_nat = [normalize_digits(d) for d in re.findall(r"\d+", normalize_digits(nat_core)) if int(d) < 500]
                num_mismatch = ("Polling Station Name" in en_col) and bool(d_en or d_nat) and (d_en != d_nat) and (sim < 0.85)
                if sim < 0.30 or num_mismatch:
                    out.append({
                        "ac_no": ac, "part_no": part, "check": "BILINGUAL_TRANSLIT_MISMATCH",
                        "detail": f"{en_col}={en_val[:30]!r} vs {nat_col}={nat_val[:30]!r} (sim={sim:.2f})",
                    })
    return out


def _run_state_qc_hook(rows: List[Dict], cfg: StateConfig) -> Tuple[List[Dict], List[Dict]]:
    """Invoke optional qc.<state>_qc.apply_state_qc(rows, cfg) if present."""
    mod_name = f"qc.{cfg.state_abb.lower()}_qc"
    try:
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "apply_state_qc"):
            return mod.apply_state_qc(rows, cfg)
    except ModuleNotFoundError:
        pass
    return rows, []


def run_qa_gate(rows: List[Dict], cfg: StateConfig) -> Dict:
    """
    Run the built-in 8-point automated QA Gate on extracted/cleaned AC rows:
      1. Male + Female + Third Gender == Total Voters
      2. Total Voters > 0 and suspicious small Ending Serial (0, 1, 2)
      3. Non-empty Polling Station Name and Polling Station Address
      4. Valid 6-digit PIN Code
      5. No leading booth numbers / bullets / symbols in Location Box fields
      6. No cross-column leak words (e.g. 'AREA') in Post Office / Police Station / Block
      7. Zero residual Indic Unicode characters in English columns
      8. No duplicate (Assembly Constituency, Part Number) keys
    Also invokes optional qc/<state>_qc.py hook.
    """
    rows, custom_flags = _run_state_qc_hook(rows, cfg)
    flags: List[Dict] = list(custom_flags)
    seen_keys = set()
    suf = cfg.regional_suffix if (cfg.dual_language and cfg.regional_suffix) else ""

    for r in rows:
        ac = str(r.get("Assembly Constituency", ""))
        part = str(r.get("Part Number", ""))
        key = (ac, part)

        # 8. Duplicate (AC, Part) & header completeness
        if key in seen_keys:
            flags.append({"ac_no": ac, "part_no": part, "check": "DUPLICATE_KEY", "detail": f"Duplicate ({ac}, {part})"})
        seen_keys.add(key)
        if part == "0":
            flags.append({"ac_no": ac, "part_no": part, "check": "PART_ZERO", "detail": "Part Number is 0"})
        if str(r.get("Parliamentary Constituency") or "0").strip() == "0" or not str(r.get("Parliamentary Constituency Name") or "").strip():
            flags.append({"ac_no": ac, "part_no": part, "check": "HEADER_MISSING", "detail": "Missing PC number or PC name"})
        if not str(r.get("Assembly Constituency Name") or "").strip():
            flags.append({"ac_no": ac, "part_no": part, "check": "HEADER_MISSING", "detail": "Missing AC name"})
        if not str(r.get("Date of Publication") or "").strip():
            flags.append({"ac_no": ac, "part_no": part, "check": "BLANK_DATE_OF_PUBLICATION", "detail": "Date of Publication is empty"})

        # 1 & 2. Demographics math + Total > 0 + small serial ending
        try:
            m = int(r.get("Number of Male Voters") or 0)
            f = int(r.get("Number of Female Voters") or 0)
            tg = int(r.get("Number of Third Gender Voters") or 0)
            tot = int(r.get("Total Number of Voters") or 0)
            s_end = int(r.get("Voter Serial Number (Ending)") or 0)
            if m + f + tg != tot:
                flags.append({"ac_no": ac, "part_no": part, "check": "VOTER_MATH_MISMATCH", "detail": f"{m}+{f}+{tg} != {tot}"})
            if tot <= 0:
                flags.append({"ac_no": ac, "part_no": part, "check": "ZERO_TOTAL_VOTERS", "detail": "Total voters is 0"})
            elif m <= 0 or f <= 0:
                flags.append({"ac_no": ac, "part_no": part, "check": "MALE_OR_FEMALE_ZERO", "detail": f"m={m}, f={f}, tot={tot}"})
            if s_end in (0, 1, 2) or (tot > 0 and s_end < tot):
                flags.append({"ac_no": ac, "part_no": part, "check": "SUSPICIOUS_SERIAL_END", "detail": f"Ending serial={s_end}, total={tot}"})
        except ValueError as exc:
            flags.append({"ac_no": ac, "part_no": part, "check": "INVALID_VOTER_INT", "detail": str(exc)})

        # 3. Polling station & Sections non-empty / non-stub
        ps_addr_val = str(r.get("Polling Station Address", "")).strip()
        if not ps_addr_val:
            flags.append({"ac_no": ac, "part_no": part, "check": "BLANK_PS_ADDRESS", "detail": "Polling Station Address is empty"})
        elif re.search(r"Nazri\s*Naksha|Cad\s*View|Front\s*View", ps_addr_val, re.I):
            flags.append({"ac_no": ac, "part_no": part, "check": "NAZRI_MAP_ADDRESS_LEAK", "detail": f"Addr={ps_addr_val[:50]!r}"})
        elif len(ps_addr_val.split()) == 1 and len(ps_addr_val) < 12:
            flags.append({"ac_no": ac, "part_no": part, "check": "SHORT_GENERIC_ADDRESS", "detail": f"Addr={ps_addr_val!r}"})
        if not str(r.get("Polling Station Name", "")).strip():
            flags.append({"ac_no": ac, "part_no": part, "check": "BLANK_PS_NAME", "detail": "Polling Station Name is empty"})
        if "Sections/Wards Covered in this Part" in r:
            sec_v = str(r.get("Sections/Wards Covered in this Part", "")).strip()
            if not sec_v or re.fullmatch(r"1\s*-\s*Section\s*1|\d+", sec_v, re.I):
                flags.append({"ac_no": ac, "part_no": part, "check": "INVALID_OR_EMPTY_SECTIONS", "detail": f"Sections={sec_v!r}"})

        # 4. 6-digit PIN Code & non-zero Ward
        ward_col = next((c for c in ("Ward", "Ward No") if c in r), "")
        if ward_col:
            w_val = str(r.get(ward_col, "")).strip()
            if w_val in ("0", "00", "000"):
                flags.append({"ac_no": ac, "part_no": part, "check": "INVALID_ZERO_WARD", "detail": f"{ward_col}={w_val!r}"})
        pin = str(r.get("PIN Code", "")).strip()
        if pin and not re.fullmatch(r"\d{6}", pin):
            flags.append({"ac_no": ac, "part_no": part, "check": "INVALID_PIN", "detail": f"PIN={pin!r}"})

        # 5 & 6. Location fields noise & cross-column leaks
        for lf in cfg.location_fields:
            if lf.lower().replace(".", "").strip() in ("pin code", "pincode", "ward no", "ward"):
                continue
            val = str(r.get(lf, "")).strip()
            if not val:
                if lf in cfg.mandatory_location_fields:
                    flags.append({"ac_no": ac, "part_no": part, "check": "EMPTY_MANDATORY_LOC", "detail": f"Empty {lf}"})
                continue
            if _NOISE_PREFIX_RE.match(val) and not (cfg.state_abb == "RJ" and _RJ_CHAK_RE.match(val)):
                flags.append({"ac_no": ac, "part_no": part, "check": "LOC_NOISE_PREFIX", "detail": f"{lf}={val!r}"})
            if re.fullmatch(r"[\d\s\-/]+", val) or re.search(r"\b\d{3}\s+\d{2,3}\b", val):
                flags.append({"ac_no": ac, "part_no": part, "check": "LOC_DIGIT_LEAK", "detail": f"{lf}={val!r}"})
            if val.upper() in _LEAK_TOKENS:
                flags.append({"ac_no": ac, "part_no": part, "check": "CROSS_COLUMN_LEAK", "detail": f"{lf}={val!r}"})
            if suf and int(ac or 0) not in cfg.english_only_acs:
                reg_loc = str(r.get(f"{lf}{suf}", "") or "").strip()
                exp_lang = "hi" if int(ac or 0) in cfg.devanagari_regional_acs else cfg.language
                exp_re = _EXPECTED_SCRIPT_RE.get(exp_lang.lower())
                if reg_loc and exp_re is not None and not exp_re.search(reg_loc):
                    flags.append({"ac_no": ac, "part_no": part, "check": "LOC_NON_INDIC_GARBAGE", "detail": f"{lf}{suf}={reg_loc!r}"})

        # 7. Zero Indic Unicode / diacritics / foreign chars in English columns + empty parentheses / label leaks
        for col, val in r.items():
            if suf and col.endswith(suf):
                continue
            if not isinstance(val, str) or not val:
                continue
            if _has_indic_unicode(val):
                flags.append({"ac_no": ac, "part_no": part, "check": "RESIDUAL_INDIC_UNICODE", "detail": f"{col}={val[:50]!r}"})
            elif any(ord(ch) > 127 for ch in val):
                flags.append({"ac_no": ac, "part_no": part, "check": "NON_ASCII_EN_TEXT", "detail": f"{col}={val[:50]!r}"})
            if _EMPTY_PAREN_RE.search(val):
                flags.append({"ac_no": ac, "part_no": part, "check": "EMPTY_PAREN_VALUE", "detail": f"{col}={val[:50]!r}"})
            if _LABEL_LEAK_RE.search(val.strip()):
                flags.append({"ac_no": ac, "part_no": part, "check": "LABEL_LEAK", "detail": f"{col}={val[:50]!r}"})

        # 9. Bilingual transliteration & regional script integrity (handles mixed-script WB configs)
        if suf:
            ac_int = int(ac) if ac.isdigit() else 0
            if ac_int in cfg.english_only_acs:
                # English-only ACs must keep regional columns blank
                for col, val in r.items():
                    if col.endswith(suf) and str(val or "").strip():
                        flags.append({"ac_no": ac, "part_no": part, "check": "UNEXPECTED_REGIONAL_TEXT", "detail": f"{col}={str(val)[:30]!r}"})
            else:
                eff_lang = "hi" if ac_int in cfg.devanagari_regional_acs else cfg.language
                flags.extend(_bilingual_pair_flags(r, ac, part, suf, eff_lang))
                for col, val in r.items():
                    if not col.endswith(suf):
                        continue
                    s_reg = str(val or "").strip()
                    if not s_reg:
                        continue
                    if re.search(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", s_reg):
                        flags.append({"ac_no": ac, "part_no": part, "check": "HANGUL_GARBAGE_IN_REGIONAL", "detail": f"{col}={s_reg[:40]!r}"})
                    elif eff_lang == "bn" and re.search(r"(?:^|[\s,\-–—()\[\]/0-9A-Za-z\u09e6-\u09ef.])[\u0981\u0982\u0983\u09bc\u09be-\u09d7\u09cd]", s_reg):
                        flags.append({"ac_no": ac, "part_no": part, "check": "LEADING_MATRA_IN_REGIONAL", "detail": f"{col}={s_reg[:40]!r}"})

    return {
        "rows_checked": len(rows),
        "flag_count": len(flags),
        "flags": flags,
        "passed": len(flags) == 0,
    }


def append_qa_report(flags: List[Dict], qa_report_path: Path, ac_num: int) -> None:
    """Persist QA flags for an AC (replacing prior flags for the same AC)."""
    kept: List[Dict] = []
    if qa_report_path.exists():
        with qa_report_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r.get("ac_no", "")) != str(ac_num):
                    kept.append(r)

    fieldnames = ["ac_no", "part_no", "check", "detail"]
    tmp = qa_report_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
        writer.writerows(flags)
    tmp.replace(qa_report_path)
