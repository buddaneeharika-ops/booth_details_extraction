import argparse
import collections
import csv
import functools
import json
import re
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config_loader import StateConfig, load_state_config
from core.exporter import rebuild_excel_from_csv
from core.gemini_cleaner import _eroll_param_matches_cover, load_eroll_params
from core.qa_gate import run_qa_gate

LOOKUPS_DIR = PIPELINE_ROOT / "lookups"
DICT_PATH = LOOKUPS_DIR / "rj_master_dictionaries.json"
LGD_PATH = LOOKUPS_DIR / "rj_lgd_lookup.json"

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
    "ळ": "l", "ऱ": "r", "ऩ": "n", "ऴ": "l",
}
_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ॲ": "e", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}
_NASALS = {"ं", "ँ"}
_LABIALS = {"प", "फ", "ब", "भ", "म", "फ़"}
_DEV_PUNCT_TRANS = str.maketrans("०१२३४५६७८९।॰", "0123456789..")
_CYRILLIC_TRANS = str.maketrans("АВЕКМНОРСТХІаеорсхі", "ABEKMHOPCTXIaeopcxi")
_GURMUKHI_TRANS = str.maketrans({
    "ੀ": "ी", "ਕ": "क", "ਟ": "ट", "ਤ": "त", "ਧ": "प",
    "ਰ": "र", "ੂ": "ू", "਼": "़", "ਚ": "च", "ਂ": "ं",
    "ਨ": "न", "ੁ": "ु", "ੱ": "", "ਠ": "ठ",
})
_OCR_PHRASE_FIXES = (
    ("ऑँधी", "आंधी"), ("आँधी", "आंधी"), ("बੀਰੂ", "बिठू"), ("ਟੀਤੀ", "टीड़ी"),
    ("डੀਤੀ", "डीडी"), ("ਨੁੱਠੀ", "ठूठी"), ("ਚੀਂछ", "छींछ"), ("डੀप्टी", "डिप्टी"),
    ("11時ᅧ", "11 क्यू"), ("2 겨", "2 यू"), ("3年市", "3 के के"), ("13年", "13 के"),
    ("3애", "3 पी पी"), ("3 番", "3 ईई"), ("4 番", "4 ईई"), ("13 ប្", "13 ए"),
    ("1-11 g", "1-11 ए ए"), ("1張", "लूटू"), (", 며", ", मूण्डवा"),
    ("ন° नाऊ", "नं. नाऊ"), ("ন° নাऊ", "नं. नाऊ"), ("ন°", "नं."), ("न°", "नं."),
    ("নাऊ", "नाऊ"), ("छতুনরা", "छछून्द्रा"), ("छछুনद্া", "छछून्द्रा"),
    ("छछুन्द्रा", "छछून्द्रा"), ("मठাठা", "मठाठा"), ("छাजা", "छाजा"),
    ("एसঙ़", "एस.ओ."), ("एশग", "एस.ओ."), ("বस", "एस.ओ."), ("ब ो", "बो"), ("ব ो", "बो"),
    ("डीड़ी", "डीडी"), ("केड़ी", "केडी"), ("जेड़ी", "जेडी"), ("8 ीडी", "8 डीडी"), ("बीजीची", "बीजीपी"),
)

_CANAL_LETTER_SEQ = sorted([
    ("डब्ल्यू", "W"), ("डब्लू", "W"), ("डबलू", "W"), ("डब्ल्यु", "W"), ("डब्लयु", "W"),
    ("डबलयु", "W"), ("डब्यू", "W"), ("डव्ल्यू", "W"), ("डबल्यू", "W"),
    ("क्यू", "Q"), ("क्यु", "Q"), ("वाई", "Y"), ("वाय", "Y"), ("एक्स", "X"),
    ("जेड", "Z"), ("जैड", "Z"), ("ज़ेड", "Z"), ("व्ही", "V"),
    ("एफ़", "F"), ("एच", "H"), ("ए", "A"), ("बी", "B"), ("सी", "C"), ("डी", "D"),
    ("ई", "E"), ("एफ", "F"), ("जी", "G"), ("आई", "I"), ("जे", "J"), ("के", "K"),
    ("एल", "L"), ("एम", "M"), ("एम्", "M"), ("एन", "N"), ("एन्", "N"), ("ओ", "O"),
    ("पी", "P"), ("आर", "R"), ("एस", "S"), ("टी", "T"), ("यू", "U"), ("यु", "U"),
    ("वी", "V"),
], key=lambda x: len(x[0]), reverse=True)


@functools.lru_cache(maxsize=65536)
def decode_hindi_canal_code(word: str, min_letters: int = 3) -> Optional[str]:
    """Decode Devanagari-spelled English canal chak/unit acronyms with backtracking (e.g. केजेडी -> KJD)."""
    if not word or word.isascii():
        return None
    w = word.replace(".", "").replace("़", "").strip()
    if not w:
        return None
    n = len(w)
    memo: Dict[int, Optional[str]] = {}

    def _dfs(idx: int) -> Optional[str]:
        if idx == n:
            return ""
        if idx in memo:
            return memo[idx]
        for k, v in _CANAL_LETTER_SEQ:
            if w.startswith(k, idx):
                rest = _dfs(idx + len(k))
                if rest is not None:
                    memo[idx] = v + rest
                    return memo[idx]
        memo[idx] = None
        return None

    decoded = _dfs(0)
    return decoded if (decoded and len(decoded) >= min_letters) else None

_CANAL_WORD_MAP = {
    "एच": "H", "क्यू": "Q", "क्यु": "Q", "बी": "B", "जी": "G", "वाई": "Y",
    "ए": "A", "सी": "C", "डी": "D", "ई": "E", "एफ": "F", "आई": "I",
    "जे": "J", "के": "K", "एल": "L", "एम": "M", "एन": "N", "ओ": "O",
    "पी": "P", "आर": "R", "एस": "S", "टी": "T", "यू": "U", "यु": "U",
    "वी": "V", "डब्ल्यू": "W", "एक्स": "X", "जेड": "Z", "जैड": "Z",
    "एलएनपी": "LNP", "बीबी": "BB", "एमएल": "ML", "डीएसएम": "DSM",
    "केएसडी": "KSD", "पीटीपी": "PTP", "पीटीडी": "PTD", "जीबी": "GB",
    "जीजी": "GG", "एफएफ": "FF", "एचएच": "HH", "केएम": "KM", "एमएलडी": "MLD",
    "केडी": "KD", "एलएम": "LM", "बीएलडी": "BLD", "एसकेएम": "SKM",
    "जीएम": "GM", "आरबी": "RB", "एनपी": "NP", "एनडी": "ND", "ईए": "EA",
    "पीडी": "PD", "जेएसडी": "JSD", "एसबी": "SB", "एलजीडब्ल्यू": "LGW",
    "एपी": "AP", "पीएस": "PS", "एसओ": "S.O.", "बीओ": "B.O.", "एचओ": "H.O.",
}


def clean_hindi_ocr(text: str) -> str:
    """Fix common Devanagari OCR glitches without altering real names."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    for bad, good in _OCR_PHRASE_FIXES:
        if bad in s:
            s = s.replace(bad, good)
    s = s.translate(_CYRILLIC_TRANS).translate(_GURMUKHI_TRANS)
    s = s.replace("॰", ".").replace("°", ".").replace("◦", ".").replace("•", ".").replace("²", ".")
    s = s.replace("–", "-").replace("—", "-").replace("“", "").replace("”", "").replace("’", "")
    s = s.replace("॥I", "").replace("॥", "")
    # OCR '0' inside Hindi abbrev like 'वि0' -> 'वि.'
    s = re.sub(r"([\u0900-\u097F])0(?=\s|$|,)", r"\1.", s)
    s = re.sub(r"([\u0900-\u097F])\*+", r"\1.", s)
    s = re.sub(r"([\u0900-\u097F])'+", r"\1.", s)
    s = s.replace("ँग्रेजी", "अँग्रेजी")
    s = s.replace("ड\u093c", "ड़").replace("ढ\u093c", "ढ़")
    s = s.replace("\u095c", "ड़").replace("\u095d", "ढ़")
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_nukta_norm(text: str) -> str:
    return clean_hindi_ocr(text).replace("ड़", "ड").replace("ढ़", "ढ").replace("ँ", "ं").replace("़", "")


@functools.lru_cache(maxsize=200000)
def transliterate_hindi_word(word: str) -> str:
    """Schwa-aware phonetic transliteration for a Hindi word."""
    if not word:
        return ""
    if word.isascii():
        return word
    w = clean_hindi_ocr(word).replace(".", "")
    if not w:
        return ""
    if w in _CANAL_WORD_MAP:
        return _CANAL_WORD_MAP[w]

    chars = list(w)
    n = len(chars)
    out: List[str] = []
    i = 0
    while i < n:
        ch = chars[i]
        # Conjunct क्ष
        if ch == "क" and i + 2 < n and chars[i + 1] == "्" and chars[i + 2] == "ष":
            out.append("ksh")
            i += 3
            if i < n and chars[i] in _MATRAS:
                out.append(_MATRAS[chars[i]])
                i += 1
            elif i < n and chars[i] != "्":
                out.append("a")
            continue
        # Conjunct ज्ञ
        if ch == "ज" and i + 2 < n and chars[i + 1] == "्" and chars[i + 2] == "ञ":
            out.append("gy")
            i += 3
            if i < n and chars[i] in _MATRAS:
                out.append(_MATRAS[chars[i]])
                i += 1
            elif i < n and chars[i] != "्":
                out.append("a")
            continue

        if ch in _CONSONANTS:
            c_rom = _CONSONANTS[ch]
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt == "़":
                if ch == "ज": c_rom = "z"
                elif ch == "फ": c_rom = "f"
                elif ch == "ड": c_rom = "r"
                elif ch == "ढ": c_rom = "rh"
                elif ch == "क": c_rom = "q"
                elif ch == "ख": c_rom = "kh"
                elif ch == "ग": c_rom = "gh"
                i += 1
                nxt = chars[i + 1] if i + 1 < n else ""

            out.append(c_rom)
            if nxt == "्":
                # Keep trailing 'a' ONLY on word-final C + ् + र cluster (e.g. भूपेन्द्र -> Bhupendra)
                if i + 3 == n and chars[i + 2] == "र":
                    out.append("ra")
                    i += 3
                    continue
                i += 2
                continue
            elif nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            elif nxt in _NASALS:
                out.append("a")
                i += 1
                continue
            else:
                if i == n - 1:
                    if len(out) == 1:
                        out.append("a")
                else:
                    out.append("a")
                i += 1
                continue
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
            i += 1
        elif ch in _NASALS:
            nxt = chars[i + 1] if i + 1 < n else ""
            if i == n - 1 and len(out) >= 2 and out[-1] == "o":
                out.append("n")
            elif nxt in _LABIALS:
                out.append("m")
            else:
                out.append("n")
            i += 1
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
        elif ch == "्" or ch == "ः":
            if ch == "ः":
                out.append("h")
            i += 1
        else:
            out.append(ch.translate(_DEV_PUNCT_TRANS))
            i += 1

    res = "".join(out)
    res = re.sub(r"ii+", "i", res)
    res = re.sub(r"aa+", "a", res)
    if word in ("का", "की", "के", "में", "से", "पर", "तक", "एवं", "व", "तथा", "और"):
        return res.lower()
    return res[:1].upper() + res[1:] if res else ""


def smart_title_en(s: str) -> str:
    """Clean ALL-CAPS English strings from eroll_params or PO into natural Title Case."""
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s).strip()
    # Keep mixed-case mostly intact, only fix ALL CAPS
    if s == s.upper() and re.search(r"[A-Z]", s):
        s = s.title()
    # Restore acronyms and small joiners
    keep_upper = {"SC", "ST", "OBC", "BO", "SO", "HO", "PO", "RS", "MDG", "LSG", "ITI", "CRPF", "BSF", "PWD", "SEZ", "LKG", "UKG", "UPS", "GPS", "GSSS", "GUPS", "GGSSS", "PM", "ML", "GG", "FF", "HH", "SS", "LNP", "GM", "DSM", "KSD", "PTP", "PTD", "RB", "NP", "ND", "HMT", "AIA", "NEB", "RK", "PIP", "VV", "BDA"}
    small = {"Ka", "Ki", "Ke", "Ko", "Me", "Mein", "Se", "Of", "And", "In", "At", "To"}
    words = s.split(" ")
    out = []
    for idx, w in enumerate(words):
        core = re.sub(r"[^A-Za-z]", "", w)
        if core.upper() in keep_upper:
            # Preserve punctuation around core
            out.append(w.upper())
        elif idx > 0 and w in small:
            out.append(w.lower())
        else:
            out.append(w)
    res = " ".join(out)
    res = re.sub(r"\bB\.o\.?", "B.O.", res, flags=re.I)
    res = re.sub(r"\bS\.o\.?", "S.O.", res, flags=re.I)
    res = re.sub(r"\bH\.o\.?", "H.O.", res, flags=re.I)
    res = re.sub(r"\bR\.s\.?", "R.S.", res, flags=re.I)
    return res


@functools.lru_cache(maxsize=65536)
def english_to_hindi_phonetic(en_text: str) -> str:
    """Conservative clean English->Devanagari fallback for GP names lacking direct Hindi village match."""
    if not en_text:
        return ""
    s = en_text.strip().lower()
    # Process word-by-word with simple consonant/vowel clusters
    toks = re.split(r"([\s\-/()]+)", s)
    out = []
    for t in toks:
        if not t or not re.search(r"[a-z]", t):
            out.append(t)
            continue
        # Simple phonetic Devanagari builder
        i = 0
        n = len(t)
        res = []
        V_IND = {"aa": "आ", "a": "अ", "ee": "ई", "i": "इ", "oo": "ऊ", "u": "उ", "ai": "ऐ", "au": "औ", "e": "ए", "o": "ओ"}
        V_MAT = {"aa": "ा", "a": "", "ee": "ी", "i": "ि", "i_end": "ी", "oo": "ू", "u": "ु", "ai": "ै", "au": "ौ", "e": "े", "o": "ो"}
        C_DE = [
            ("ksh", "क्ष"), ("chh", "छ"), ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"),
            ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"), ("rh", "ढ़"),
            ("k", "क"), ("g", "ग"), ("j", "ज"), ("t", "त"), ("d", "द"), ("n", "न"),
            ("p", "प"), ("f", "फ"), ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"),
            ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"), ("z", "ज़"), ("q", "क"), ("c", "क"),
        ]
        while i < n:
            matched_c = None
            for k_c, h_c in C_DE:
                if t.startswith(k_c, i):
                    matched_c = (k_c, h_c)
                    break
            if matched_c:
                k_c, h_c = matched_c
                i += len(k_c)
                # Check nasal n/m before consonant
                if k_c in ("n", "m") and res and i < n and t[i] not in "aeiouy":
                    res.append("ं")
                    continue
                # Check vowel after consonant
                v_match = None
                for vk in ("aa", "ee", "oo", "ai", "au", "a", "i", "u", "e", "o"):
                    if t.startswith(vk, i):
                        v_match = vk
                        break
                if v_match:
                    if v_match == "i" and i + 1 == n:
                        res.append(h_c + "ी")
                    elif v_match == "a" and i + 1 == n:
                        res.append(h_c + "ा")
                    else:
                        res.append(h_c + V_MAT[v_match])
                    i += len(v_match)
                else:
                    res.append(h_c)
                    if i < n and t[i] not in "aeiouy" and not (t[i] in ("n", "m") and i + 1 < n and t[i + 1] not in "aeiouy"):
                        res.append("्")
            else:
                v_match = None
                for vk in ("aa", "ee", "oo", "ai", "au", "a", "i", "u", "e", "o"):
                    if t.startswith(vk, i):
                        v_match = vk
                        break
                if v_match:
                    res.append(V_IND[v_match])
                    i += len(v_match)
                else:
                    i += 1
        out.append("".join(res))
    return "".join(out)


class RJZeroCostCleaner:
    def __init__(self):
        self.dicts = json.loads(DICT_PATH.read_text(encoding="utf-8"))
        self.lgd = json.loads(LGD_PATH.read_text(encoding="utf-8"))
        self.phrase_rules = sorted(self.dicts["rj_phrase_rules"], key=lambda x: len(x[0]), reverse=True)
        self.phrase_map = dict(self.phrase_rules)
        self.phrase_re = re.compile("|".join(re.escape(p) for p, _ in self.phrase_rules))
        self.token_vocab = self.dicts["rj_token_vocab"]
        self._text_cache: Dict[str, str] = {}
        self._en2hi_cache: Dict[Tuple[str, str, bool], str] = {}
        self._lgd_v_cache: Dict[Tuple[str, str, str], Optional[str]] = {}
        self.dist_aliases = self.dicts["dist_aliases"]
        self.dist_canon_hi = self.dicts["dist_canon_hi"]
        self.en_to_hi_dist = {k.lower(): v for k, v in self.dist_canon_hi.items()}
        self.rev_canal = {v.upper(): k for k, v in _CANAL_WORD_MAP.items()}
        self.rev_canal.update({
            "BO": "बी.ओ.", "B.O.": "बी.ओ.", "B.O": "बी.ओ.",
            "SO": "एस.ओ.", "S.O.": "एस.ओ.", "S.O": "एस.ओ.",
            "HO": "एच.ओ.", "H.O.": "एच.ओ.", "H.O": "एच.ओ.",
            "GPO": "जी.पी.ओ.", "G.P.O.": "जी.पी.ओ.", "G.P.O": "जी.पी.ओ.",
            "PO": "पी.ओ.", "P.O.": "पी.ओ.", "P.O": "पी.ओ.",
            "RS": "आर.एस.", "R.S.": "आर.एस.", "R.S": "आर.एस.",
            "JN": "जं.", "JN.": "जं.", "LSG": "एल.एस.जी.", "MDG": "एम.डी.जी.",
            "GPO.": "जी.पी.ओ.",
        })
        self.en_to_hi_tok = {
            "city": "सिटी", "bazar": "बाजार", "town": "टाउन", "chak": "चक",
            "chotti": "छोटी", "chhoti": "छोटी", "head": "हेड", "college": "कॉलेज",
            "railway": "रेलवे", "station": "स्टेशन", "road": "रोड", "nagar": "नगर",
            "basti": "बस्ती", "ganj": "गंज", "cantt": "कैंट", "pura": "पुरा",
            "kalan": "कलां", "khurd": "खुर्द", "ji": "जी", "sri": "श्री",
            "shri": "श्री", "marg": "मार्ग", "chowk": "चौक", "vihar": "विहार",
            "colony": "कॉलोनी", "gaon": "गांव", "ki": "की", "ka": "का", "ke": "के",
            "road": "रोड", "gate": "गेट", "part": "भाग", "left": "बायां", "right": "दायां",
            "govt": "राजकीय", "govt.": "राजकीय", "school": "विद्यालय", "primary": "प्राथमिक",
            "high": "उच्च", "secondary": "माध्यमिक", "middle": "मध्य", "room": "कमरा",
            "east": "पूर्वी", "west": "पश्चिमी", "north": "उत्तरी", "south": "दक्षिणी",
            "ward": "वार्ड", "no.": "नं.", "no": "नं.",
        }

        self.lgd_sd_sk = {d: {self._skel(sd): sd for sd in sds} for d, sds in self.lgd["subdistricts_by_dist"].items()}
        self.lgd_v_sk = collections.defaultdict(lambda: collections.defaultdict(list))
        vill_sds = collections.defaultdict(set)
        for k, vs in self.lgd["villages_by_dist_sd_en"].items():
            d, sd = k.split("|", 1)
            for v in vs:
                s1 = self._skel(v)
                self.lgd_v_sk[d][s1].append((sd, v))
                s2 = s1.replace("d", "r")
                if s2 != s1:
                    self.lgd_v_sk[d][s2].append((sd, v))
                vill_sds[(d.lower(), v.lower())].add(sd)
        self.vill_to_sd_unique = {k: next(iter(v)) for k, v in vill_sds.items() if len(v) == 1}

        # District + English Village -> Official Hindi name (dicts + LGD Hindi + corpus backfilled later)
        self.en_to_hi_vill = {}
        for sec_name in ("dist_canon_hi",):
            for e_v, h_v in self.dicts[sec_name].items():
                self.en_to_hi_vill.setdefault(("", e_v.lower()), h_v)
        for sec_name in ("tehsil_explicit", "ps_explicit", "vill_explicit", "po_explicit", "ac_map", "pc_map"):
            for _raw_k, pair in self.dicts[sec_name].items():
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                hv, ev = pair
                if not hv or not ev or not re.search(r"[\u0900-\u097F]", hv):
                    continue
                ev_clean = re.sub(r"\s*\([^)]*\)\s*$", "", ev).strip()
                hv_clean = re.sub(r"\s*\([^)]*\)\s*$", "", hv).strip()
                ev_base = re.sub(r"\s+(?:B\.O\.|S\.O\.|H\.O\.|P\.O\.|G\.P\.O\.)$", "", ev_clean, flags=re.I).strip()
                hv_base = re.sub(r"\s+(?:बी\.ओ\.|एस\.ओ\.|एच\.ओ\.|पी\.ओ\.|जी\.पी\.ओ\.)$", "", hv_clean).strip()
                if ev_base and hv_base:
                    self.en_to_hi_vill.setdefault(("", ev_base.lower()), hv_base)
        for k, v_en in self.lgd["villages_by_dist_hi"].items():
            d, v_hi = k.split("|", 1)
            self.en_to_hi_vill[(d.lower(), v_en.lower())] = v_hi

    @staticmethod
    def _dev_norm(s: str) -> str:
        return clean_hindi_ocr(s).replace("ँ", "ं").replace("़", "")

    @staticmethod
    def _skel(s: str) -> str:
        if re.search(r"[\u0900-\u097F\u0A00-\u0A7F]", s or ""):
            s = " ".join(transliterate_hindi_word(w) for w in re.split(r"[\s\-]+", s.strip()))
        s = s.lower()
        s = re.sub(r"[^a-z0-9]", "", s)
        for a, b in (
            ("kh", "k"), ("gh", "g"), ("chh", "c"), ("ch", "c"), ("jh", "j"),
            ("th", "t"), ("dh", "d"), ("ph", "f"), ("bh", "b"), ("sh", "s"),
            ("rh", "r"), ("w", "v"), ("v", "b"), ("q", "k"), ("z", "j"), ("oo", "u"), ("ee", "i"),
        ):
            s = s.replace(a, b)
        s = re.sub(r"[aeiouyh]", "", s)
        return re.sub(r"(.)\1+", r"\1", s)

    @staticmethod
    def _vowel_sim(hi_raw: str, en_cand: str) -> float:
        rom = " ".join(transliterate_hindi_word(w) for w in re.split(r"\s+", hi_raw.strip())).lower().replace(" ", "")
        en = en_cand.lower().replace(" ", "")
        if not rom or not en:
            return 0.0

        def nv(x: str) -> str:
            x = x.replace("aa", "a").replace("ee", "i").replace("oo", "u")
            x = x.replace("w", "v").replace("sh", "s").replace("kh", "k").replace("gh", "g")
            x = x.replace("chh", "c").replace("ch", "c").replace("jh", "j").replace("th", "t")
            x = x.replace("dh", "d").replace("ph", "f").replace("bh", "b").replace("rh", "r").replace("y", "i")
            return re.sub(r"(.)\1+", r"\1", x)

        r_end_a, e_end_a = hi_raw.endswith("ा"), en.endswith("a")
        r_end_i, e_end_i = hi_raw.endswith(("ि", "ी")), en.endswith(("i", "y", "ee"))
        if (r_end_i and not e_end_i and e_end_a) or (r_end_a and not e_end_a and e_end_i):
            return 0.0
        if hi_raw.endswith(("पुर", "गढ़", "गढ")) and en.endswith("pura"):
            return 0.0
        if re.search(r"[\s\-][abcd]$", en) and not re.search(r"(?:[\s\-]|^)(?:ए|बी|सी|डी|अ|ब|स|द|[abcd])$", hi_raw, re.I):
            return 0.0
        return SequenceMatcher(None, nv(rom), nv(en)).ratio()

    def _match_lgd_village(self, d_en: str, sd_en: str, v_raw: str) -> Optional[str]:
        if not v_raw or not d_en:
            return None
        ck = (d_en, sd_en, v_raw)
        if ck in self._lgd_v_cache:
            return self._lgd_v_cache[ck]
        v_clean = clean_hindi_ocr(v_raw)
        v_hi_key = f"{d_en}|{self._dev_norm(v_clean)}"
        if v_hi_key in self.lgd["villages_by_dist_hi"]:
            res = self.lgd["villages_by_dist_hi"][v_hi_key]
            self._lgd_v_cache[ck] = res
            return res
        if re.search(r"\d", v_clean):
            rom_v = self._translate_text(v_clean).lower().replace(" ", "")
            res = None
            for _sd, vc in self.lgd_v_sk.get(d_en, {}).get(self._skel(v_clean), []):
                if vc.lower().replace(" ", "") == rom_v:
                    res = vc
                    break
            self._lgd_v_cache[ck] = res
            return res
        sv = self._skel(v_clean)
        cands = list(self.lgd_v_sk.get(d_en, {}).get(sv, [])) + list(self.lgd_v_sk.get(d_en, {}).get(sv.replace("d", "r"), []))
        if not cands:
            self._lgd_v_cache[ck] = None
            return None
        best_v, best_score = None, 0.0
        for sd_c, vc in cands:
            sim = self._vowel_sim(v_clean, vc)
            bonus = 0.05 if (sd_en and sd_c == sd_en) else 0.0
            if sim >= 0.80 and (sim + bonus) > best_score:
                best_score = sim + bonus
                best_v = vc
        self._lgd_v_cache[ck] = best_v
        return best_v

    def _translate_text(self, text: str, local_place_hints: Optional[Dict[str, str]] = None) -> str:
        """Translate Rajasthan Hindi phrase/address/section into natural plain ASCII English."""
        if not text:
            return ""
        ck = (text, tuple(sorted(local_place_hints.items())) if local_place_hints else ())
        if ck in self._text_cache:
            return self._text_cache[ck]
        s = clean_hindi_ocr(text).translate(_DEV_PUNCT_TRANS)

        s = re.sub(r"रा\s*\.\s*उ\s*\.\s*मा\s*\.\s*वि\s*\.?", "रा.उ.मा.वि.", s)
        s = re.sub(r"रा\s*\.\s*बा\s*\.\s*उ\s*\.\s*मा\s*\.\s*वि\s*\.?", "रा.बा.उ.मा.वि.", s)
        s = re.sub(r"रा\s*\.\s*उ\s*\.\s*प्रा\s*\.\s*वि\s*\.?", "रा.उ.प्रा.वि.", s)
        s = re.sub(r"रा\s*\.\s*प्रा\s*\.\s*वि\s*\.?", "रा.प्रा.वि.", s)
        s = re.sub(r"रा\s*\.\s*मा\s*\.\s*वि\s*\.?", "रा.मा.वि.", s)

        # Natural English inversion for Hindi spatial postpositions within comma clauses
        s = re.sub(r"(?:^|(?<=,\s))([^,\n]+?)\s+के\s+पास[़]?\b", lambda m: f"Near {m.group(1).strip()}", s)
        s = re.sub(r"(?:^|(?<=,\s))([^,\n]+?)\s+के\s+सामने[़]?\b", lambda m: f"In front of {m.group(1).strip()}", s)
        s = re.sub(r"(?:^|(?<=,\s))([^,\n]+?)\s+के\s+पीछे[़]?\b", lambda m: f"Behind {m.group(1).strip()}", s)

        # Match local place hints both with and without nukta (बुडकिया / बुड़किया)
        if local_place_hints:
            norm_s = strip_nukta_norm(s)
            for hi_p, en_p in sorted(local_place_hints.items(), key=lambda x: len(x[0]), reverse=True):
                if not hi_p or not en_p or len(hi_p) < 2:
                    continue
                hi_n = strip_nukta_norm(hi_p)
                if hi_p in s:
                    s = re.sub(rf"(?<![\u0900-\u097F]){re.escape(hi_p)}(?![\u0900-\u097F])", f" {en_p} ", s)
                elif hi_n in norm_s:
                    # Replace nukta-insensitive match in original s by building flexible regex
                    flex = "".join(r"[डड़]" if c in ("ड", "ड़") else (r"[ढढ़]" if c in ("ढ", "ढ़") else re.escape(c)) for c in hi_n)
                    s = re.sub(rf"(?<![\u0900-\u097F]){flex}(?![\u0900-\u097F])", f" {en_p} ", s)

        s = self.phrase_re.sub(lambda m: f" {self.phrase_map[m.group(0)]} ", s)

        parts = re.split(r"([\s,;/()\-]+)", s)
        out_parts: List[str] = []
        prev_is_digit = False
        for p in parts:
            if not p:
                continue
            if re.search(r"[\u0900-\u097F]", p):
                m = re.match(r"^([^a-zA-Z0-9\u0900-\u097F]*)(.*?)([^a-zA-Z0-9\u0900-\u097F]*)$", p)
                pre, core, post = m.groups() if m else ("", p, "")
                en_w = self.token_vocab.get(core)
                if not en_w and prev_is_digit:
                    en_w = decode_hindi_canal_code(core, min_letters=2)
                if not en_w:
                    en_w = decode_hindi_canal_code(core, min_letters=3) or transliterate_hindi_word(core)
                out_parts.append(f"{pre}{en_w}{post}")
                prev_is_digit = False
            else:
                out_parts.append(p)
                if not p.isspace() and p not in ("-", "/"):
                    prev_is_digit = bool(re.search(r"\d$", p.strip()))

        res = "".join(out_parts)
        res = re.sub(r"\s*,\s*", ", ", res)
        res = re.sub(r"(?:,\s*){2,}", ", ", res)
        res = re.sub(r"\s+", " ", res).strip(" ,")
        res = unicodedata.normalize("NFKD", res)
        res = "".join(ch for ch in res if unicodedata.category(ch) != "Mn")
        res = re.sub(r"[^\x00-\x7F]+", "", res)
        res = re.sub(r"\s+", " ", res).strip(" ,")
        if len(self._text_cache) < 400000:
            self._text_cache[ck] = res
        return res

    def _english_place_to_hindi(self, d_en: str, en_text: str, is_po: bool = False) -> str:
        """Convert clean ASCII English place/PO name into natural Devanagari using LGD + reverse canal maps."""
        if not en_text:
            return ""
        s = re.sub(r"\s+", " ", str(en_text)).strip()
        if not s:
            return ""
        ck = (d_en.lower(), s, is_po)
        if ck in self._en2hi_cache:
            return self._en2hi_cache[ck]

        # Handle parenthetical recursively, e.g. '8 LLG (Lalgarh)' or 'Anandpuri S.O. (Banswara)'
        m_par = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", s)
        if m_par:
            main_hi = self._english_place_to_hindi(d_en, m_par.group(1).strip(), is_po=is_po)
            sub_hi = self._english_place_to_hindi(d_en, m_par.group(2).strip(), is_po=False)
            ans = f"{main_hi} ({sub_hi})" if sub_hi else main_hi
            self._en2hi_cache[ck] = ans
            return ans

        po_suf_hi = ""
        core = s
        if is_po:
            m_ps = re.search(r"[\s,]+(B\.?O\.?|S\.?O\.?|H\.?O\.?|G\.?P\.?O\.?|P\.?O\.?)$", s, re.I)
            if m_ps:
                tok_u = re.sub(r"[^A-Z]", "", m_ps.group(1).upper())
                po_suf_hi = self.rev_canal.get(tok_u, "")
                core = s[:m_ps.start()].strip(" ,.")

        # Exact multi-word lookup in LGD/corpus villages or District canon
        c_low = core.lower()
        hit = (
            self.en_to_hi_vill.get((d_en.lower(), c_low))
            or self.en_to_hi_vill.get(("", c_low))
            or self.en_to_hi_dist.get(c_low)
        )
        if hit:
            ans = f"{hit} {po_suf_hi}".strip() if po_suf_hi else hit
            self._en2hi_cache[ck] = ans
            return ans

        # Token-by-token conversion (handles hyphenated & glued canal codes like 5 KSD-B, 3Q, 23Z)
        out_toks: List[str] = []
        for seg in re.split(r"(\s+|-|(?<=\d)(?=[A-Za-z])|(?<=[A-Za-z])(?=\d))", core):
            if not seg:
                continue
            if seg == "-" or seg.isspace():
                out_toks.append(seg)
                continue
            if out_toks and out_toks[-1] != "-" and not out_toks[-1].isspace():
                out_toks.append(" ")
            seg_u = seg.upper()
            seg_l = seg.lower()
            if seg.isdigit():
                out_toks.append(seg)
            elif seg_u in self.rev_canal:
                out_toks.append(self.rev_canal[seg_u])
            elif seg_l in self.en_to_hi_tok:
                out_toks.append(self.en_to_hi_tok[seg_l])
            elif (d_en.lower(), seg_l) in self.en_to_hi_vill:
                out_toks.append(self.en_to_hi_vill[(d_en.lower(), seg_l)])
            elif ("", seg_l) in self.en_to_hi_vill:
                out_toks.append(self.en_to_hi_vill[("", seg_l)])
            elif seg_l in self.en_to_hi_dist:
                out_toks.append(self.en_to_hi_dist[seg_l])
            elif re.fullmatch(r"(?:[A-Z]\.?){1,4}", seg_u) and (seg_u in {"A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z"} or "." in seg or (seg == seg.upper() and len(seg) <= 4) or (2 <= len(seg) <= 4 and not re.search(r"[aeiouy]", seg_l))):
                letters = [c for c in seg_u if c.isalpha()]
                out_toks.append(".".join(self.rev_canal.get(c, c) for c in letters) if "." in seg else "".join(self.rev_canal.get(c, c) for c in letters))
            else:
                out_toks.append(english_to_hindi_phonetic(seg))
        core_hi = re.sub(r"\s+", " ", "".join(out_toks)).strip()
        ans = f"{core_hi} {po_suf_hi}".strip() if po_suf_hi else core_hi
        if len(self._en2hi_cache) < 200000:
            self._en2hi_cache[ck] = ans
        return ans

    def clean_post_office(self, d_en: str, po_raw: str) -> Tuple[str, str]:
        if not po_raw:
            return "", ""
        po_c = clean_hindi_ocr(po_raw)
        for key in (po_raw, po_c):
            if key in self.dicts["po_explicit"]:
                return tuple(self.dicts["po_explicit"][key])

        # Fix Regional College Aumer (H -> Ajmer S.O.
        if re.search(r"REGIONAL COLLEGE A[UJ]MER", po_c, re.I):
            return "रीजनल कॉलेज अजमेर एस.ओ.", "Regional College Ajmer S.O."

        # Fix garbled S.O. / B.O. tails after ALL-CAPS English PO heads (e.g. 'ANANDPURI % (BANSWARA)', 'PAWANPURI q%े (BIKANER)', 'GANGAPUR (BHILWARA) q')
        m_po_garb = re.match(
            r"^([A-Z][A-Z0-9 .&'\-]{2,}?(?:\s*\([A-Z ]+\))?)\s+(?:[($8]*[%$]+[A-Za-z\u0900-\u0DFF%]*|q[A-Za-z\u0900-\u0DFF%]*|[qtTe]|(?<=CITY )H|(?<=NAGAR )H|(?<=JI )H|(?<=GAON )H|(?<=PEETH )H|(?<=HINDUMALKOTE )H|(?<=CHOWK )H)(?:\s*\(([A-Za-z ]+)\))?\s*$",
            po_c,
        )
        if m_po_garb:
            head_t = smart_title_en(m_po_garb.group(1).strip())
            city_raw = (m_po_garb.group(2) or "").strip()
            city_en = f" ({smart_title_en(city_raw)})" if city_raw else ""
            city_hi = f" ({self._english_place_to_hindi(d_en, city_raw)})" if city_raw else ""
            # Handle trailing parenthetical inside head_t if city_raw was empty (e.g. 'GANGAPUR (BHILWARA) q')
            m_inner = re.match(r"^(.+?)\s*\(([^()]+)\)$", head_t)
            if m_inner and not city_raw:
                base_h = m_inner.group(1).strip()
                par_h = m_inner.group(2).strip()
                en = f"{base_h} S.O. ({par_h})"
                hi = f"{self._english_place_to_hindi(d_en, base_h)} एस.ओ. ({self._english_place_to_hindi(d_en, par_h)})"
            else:
                en = f"{head_t} S.O.{city_en}"
                hi = f"{self._english_place_to_hindi(d_en, head_t)} एस.ओ.{city_hi}"
            return hi, en

        if po_c.isascii():
            en = smart_title_en(po_c)
            en = re.sub(r"(\s+)(BO)\b", r"\1B.O.", en)
            en = re.sub(r"(\s+)(SO)\b", r"\1S.O.", en)
            en = re.sub(r"(\s+)(HO)\b", r"\1H.O.", en)
            en = re.sub(r"(\s+)(PO)\b", r"\1P.O.", en)
            en = re.sub(r"(\s+)(G\.?P\.?O\.?)\b", r"\1G.P.O.", en)
            hi = self._english_place_to_hindi(d_en, en, is_po=True)
            return hi, en

        po_c = re.sub(r"बी\s*[0.]\s*ओ\s*[0.]?", "बी.ओ.", po_c)
        po_c = re.sub(r"एस\s*[0.]\s*ओ\s*[0.]?", "एस.ओ.", po_c)
        po_c = re.sub(r"एच\s*[0.]\s*ओ\s*[0.]?", "एच.ओ.", po_c)
        po_c = re.sub(r"बो\s*\.\s*ओ\s*\.?", "बी.ओ.", po_c)
        po_c = re.sub(r"\.O$", " बी.ओ.", po_c)

        m_pre = re.match(r"^(बी\.?\s*ओ\.?|पी\.?\s*ओ\.?)\s+(.+)$", po_c)
        if m_pre:
            ptok, rest = m_pre.group(1), m_pre.group(2).strip()
            po_c = f"{rest} {'बी.ओ.' if 'बी' in ptok else 'पी.ओ.'}"

        # English head + garbled Hindi/ASCII trailing SO/BO/HO
        m_garb = re.match(r"^([A-Za-z0-9 .@()\-&]{3,}?)\s+([^\x00-\x7F].*?)$", po_c)
        if m_garb:
            eng_head, tail = m_garb.group(1).strip(), m_garb.group(2).strip()
            if "ब" in tail or "ব" in tail or re.search(r"\bBO\b", tail, re.I):
                suf_en, suf_hi = "B.O.", "बी.ओ."
            elif "है" in tail or "एच" in tail or re.search(r"\bHO\b", tail, re.I):
                suf_en, suf_hi = "H.O.", "एच.ओ."
            else:
                suf_en, suf_hi = "S.O.", "एस.ओ."
            m_city = re.search(r"\(([A-Za-z ]+)\)", tail)
            city_s = f" ({m_city.group(1).title()})" if m_city else ""
            city_hi = f" ({self._english_place_to_hindi(d_en, m_city.group(1))})" if m_city else ""
            en_head_t = smart_title_en(eng_head)
            hi_head = self._english_place_to_hindi(d_en, en_head_t)
            return f"{hi_head} {suf_hi}{city_hi}", f"{en_head_t} {suf_en}{city_s}"

        suf_en, suf_hi = "", ""
        base = po_c
        m_suf = re.search(
            r"[\s,]+(B\.?O\.?|S\.?O\.?|H\.?O\.?|P\.?O\.?|BO|SO|HO|PO|बी\.?\s*ओ\.?|बि\.?\s*ओ\.?|बी\.?|एस\.?\s*ओ\.?|एसओ|एसो|एसौ|एसऔ|एस\s*औ|अस\s*ओ|एच\.?\s*ओ\.?|पी\.?\s*ओ\.?|पीओ)(?:\s*\(([^)]+)\))?\s*$",
            po_c, re.I,
        )
        if m_suf:
            tok = m_suf.group(1).upper().replace(".", "").replace(" ", "")
            paren = (m_suf.group(2) or "").strip()
            if "B" in tok or "बी" in tok or "बि" in tok:
                suf_en, suf_hi = "B.O.", "बी.ओ."
            elif "H" in tok or "एच" in tok:
                suf_en, suf_hi = "H.O.", "एच.ओ."
            elif "P" in tok or "पी" in tok:
                suf_en, suf_hi = "P.O.", "पी.ओ."
            else:
                suf_en, suf_hi = "S.O.", "एस.ओ."
            base = po_c[:m_suf.start()].strip()
            po_c = f"{base} {suf_hi}" + (f" ({paren})" if paren else "")

        lgd_hit = self._match_lgd_village(d_en, "", base)
        if not lgd_hit:
            sk = self._skel(base)
            if sk in self.lgd_sd_sk.get(d_en, {}) and self._vowel_sim(base, self.lgd_sd_sk[d_en][sk]) >= 0.80:
                lgd_hit = self.lgd_sd_sk[d_en][sk]

        base_en = lgd_hit or self._translate_text(base)
        en = f"{base_en} {suf_en}".strip()
        return po_c, en

    def clean_ward(self, ward_raw: str, has_gp: bool) -> Tuple[str, str]:
        if not ward_raw:
            return "", ""
        w_c = clean_hindi_ocr(ward_raw).translate(_DEV_PUNCT_TRANS)
        # Rural cover pages sometimes OCR empty ':' as bare '1'
        if has_gp and w_c.strip() in ("1", "0"):
            return "", ""
        m = re.search(r"(\d+)", w_c)
        if m and ("वार्ड" in w_c or "ward" in w_c.lower() or w_c.isdigit()):
            num = m.group(1)
            if num == "0":
                return "", ""
            return f"वार्ड संख्या {num}", f"Ward No. {num}"
        return w_c, self._translate_text(w_c)

    def run_full_state(self, write_outputs: bool = True) -> None:
        t0 = time.time()
        cfg = load_state_config("RJ")
        raw_dir = cfg.output_dir / "raw_ocr"
        files = sorted(raw_dir.glob("ac_*.jsonl"))
        all_raw: List[Dict] = []
        for f in files:
            for l in f.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    all_raw.append(json.loads(l))
        print(f"Loaded {len(all_raw)} raw Stage-1 rows from {len(files)} ACs.", flush=True)

        # Single-pass load of ECI eroll_params for all ACs
        ep_by_ac: Dict[int, Dict[int, Dict[str, str]]] = collections.defaultdict(dict)
        ep_path = cfg.resolve_eroll_params_path()
        if ep_path and ep_path.exists():
            with ep_path.open("r", encoding="utf-8-sig", errors="replace") as f:
                for er in csv.DictReader(f):
                    try:
                        ep_by_ac[int(er["acNumber"])][int(er["partNumber"])] = er
                    except Exception:
                        continue
        print(f"Loaded ECI eroll_params for {len(ep_by_ac)} ACs.", flush=True)

        # Precompute AC majority District & reverse (dist_en, vill_en) -> vill_hi & tehsil_en -> tehsil_hi from corpus
        by_ac_d = collections.defaultdict(collections.Counter)
        for r in all_raw:
            d = self.dist_aliases.get((r.get("location_raw") or {}).get("District", "").strip())
            if d:
                by_ac_d[r["ac_no"]][d] += 1
        ac_dist = {ac: cnt.most_common(1)[0][0] for ac, cnt in by_ac_d.items()}

        corp_v_hi = collections.defaultdict(collections.Counter)
        corp_t_hi = collections.defaultdict(collections.Counter)
        for r in all_raw:
            loc = r.get("location_raw") or {}
            d_en = self.dist_aliases.get((loc.get("District") or "").strip()) or ac_dist.get(r["ac_no"], "")
            v_raw = clean_hindi_ocr(loc.get("Main Town or Village") or "")
            if d_en and v_raw and re.search(r"[\u0900-\u097F]", v_raw):
                v_lgd = self._match_lgd_village(d_en, "", v_raw)
                if v_lgd:
                    corp_v_hi[(d_en.lower(), v_lgd.lower())][v_raw] += 1
                    corp_v_hi[("", v_lgd.lower())][v_raw] += 1
            po_c_hi = clean_hindi_ocr(loc.get("Post Office") or "")
            if d_en and po_c_hi and re.search(r"[\u0900-\u097F]", po_c_hi):
                po_base_hi = re.sub(r"\s*(?:बी\.?\s*ओ\.?|एस\.?\s*ओ\.?|एच\.?\s*ओ\.?|पी\.?\s*ओ\.?|बीओ|एसओ|एचओ).*$", "", po_c_hi).strip()
                if po_base_hi and re.search(r"[\u0900-\u097F]", po_base_hi):
                    v_lgd_po = self._match_lgd_village(d_en, "", po_base_hi)
                    if v_lgd_po:
                        corp_v_hi[(d_en.lower(), v_lgd_po.lower())][po_base_hi] += 1
                        corp_v_hi[("", v_lgd_po.lower())][po_base_hi] += 1
            t_raw = clean_hindi_ocr(loc.get("Tehsil") or "")
            if d_en and t_raw and re.search(r"[\u0900-\u097F]", t_raw):
                if t_raw in self.dicts["tehsil_explicit"]:
                    t_hi_c, t_en_c = self.dicts["tehsil_explicit"][t_raw]
                    corp_t_hi[(d_en.lower(), t_en_c.lower())][t_hi_c] += 1
                else:
                    sk_t = self._skel(t_raw)
                    sd_h = self.lgd_sd_sk.get(d_en, {}).get(sk_t) or self.lgd_sd_sk.get(d_en, {}).get(sk_t.replace("d", "r"))
                    if sd_h:
                        corp_t_hi[(d_en.lower(), sd_h.lower())][t_raw] += 1
        for k, cnt in corp_v_hi.items():
            self.en_to_hi_vill.setdefault(k, cnt.most_common(1)[0][0])
        en_to_hi_tehsil = {k: cnt.most_common(1)[0][0] for k, cnt in corp_t_hi.items()}
        for _raw_t, (th, te) in self.dicts["tehsil_explicit"].items():
            en_to_hi_tehsil.setdefault(("", te.lower()), th)

        # Clean rows
        final_rows: List[Dict] = []
        stats = collections.Counter()

        all_raw.sort(key=lambda x: (int(x["ac_no"]), int(x["part_no"])))
        for idx_r, r in enumerate(all_raw, 1):
            if idx_r % 20000 == 0:
                print(f"  Cleaned {idx_r}/{len(all_raw)} ({time.time() - t0:.1f}s)...", flush=True)
            ac = int(r["ac_no"])
            pt = int(r["part_no"])
            pc = int(r.get("pc_no") or 0)

            # 1. AC & PC Name
            ac_hi, ac_en = self.dicts["ac_map"].get(str(ac), (clean_hindi_ocr(r.get("ac_name", "")), ""))
            pc_hi, pc_en = self.dicts["pc_map"].get(str(pc), (clean_hindi_ocr(r.get("pc_name", "")), ""))
            if not ac_en:
                ac_en = self._translate_text(ac_hi)
            if not pc_en:
                pc_en = self._translate_text(pc_hi)

            # 2. District
            loc = r.get("location_raw") or {}
            d_raw = (loc.get("District") or "").strip()
            d_en = self.dist_aliases.get(d_raw) or ac_dist.get(ac, "")
            d_hi = self.dist_canon_hi.get(d_en, clean_hindi_ocr(d_raw))

            # 3. Tehsil
            t_raw = (loc.get("Tehsil") or "").strip()
            if t_raw in self.dicts["tehsil_explicit"]:
                t_hi, t_en = self.dicts["tehsil_explicit"][t_raw]
                stats["tehsil_explicit"] += 1
            elif t_raw:
                t_hi = clean_hindi_ocr(t_raw)
                sk_t = self._skel(t_hi)
                sd_hit = self.lgd_sd_sk.get(d_en, {}).get(sk_t) or self.lgd_sd_sk.get(d_en, {}).get(sk_t.replace("d", "r"))
                if sd_hit and self._vowel_sim(t_hi, sd_hit) >= 0.72:
                    t_en = sd_hit
                    stats["tehsil_lgd"] += 1
                else:
                    t_en = self._translate_text(t_hi)
                    stats["tehsil_translit"] += 1
            else:
                t_hi, t_en = "", ""

            # 4. Main Town or Village
            v_raw = (loc.get("Main Town or Village") or "").strip()
            psn_raw_full = clean_hindi_ocr(r.get("ps_name_raw") or "")
            # Fix '30' misread of '3Q' in Ganganagar chaks when PS Name has '3 क्यू' / '3 Q'
            if v_raw == "30" and ("3 क्यू" in psn_raw_full or "3 क्यु" in psn_raw_full):
                v_raw = "3Q"
            elif v_raw == "2 औ":
                v_raw = "2 ओ"
            # Non-canal districts (AC > 15) sometimes OCR colon ':' before village name as '1 ' / '१ '
            if ac > 15 and re.match(r"^[1१]\s+[^\d१२३४५६७८९०]{3,}", v_raw):
                v_raw = re.sub(r"^[1१]\s+", "", v_raw).strip()

            if v_raw in self.dicts["vill_explicit"]:
                v_hi, v_en = self.dicts["vill_explicit"][v_raw]
                stats["vill_explicit"] += 1
            elif v_raw:
                v_hi = clean_hindi_ocr(v_raw)
                lgd_v = self._match_lgd_village(d_en, t_en, v_hi)
                if lgd_v:
                    v_en = lgd_v
                    stats["vill_lgd"] += 1
                elif v_hi.isascii():
                    v_en = smart_title_en(v_hi)
                    v_hi = self._english_place_to_hindi(d_en, v_en, is_po=False)
                    stats["vill_ascii"] += 1
                else:
                    v_en = self._translate_text(v_hi)
                    stats["vill_translit"] += 1
            else:
                v_hi, v_en = "", ""

            # Backfill blank Tehsil ONLY when (District, LGD_Village) maps uniquely to 1 Subdistrict
            if not t_en and v_en and d_en:
                uniq_sd = self.vill_to_sd_unique.get((d_en.lower(), v_en.lower()))
                if uniq_sd:
                    t_en = uniq_sd
                    t_hi = (
                        en_to_hi_tehsil.get((d_en.lower(), uniq_sd.lower()))
                        or en_to_hi_tehsil.get(("", uniq_sd.lower()))
                        or self._english_place_to_hindi(d_en, uniq_sd)
                    )
                    stats["tehsil_backfilled_lgd"] += 1

            # Ensure District/Tehsil/Village Hindi columns never stay ASCII when Devanagari mapping exists
            if d_hi and not re.search(r"[\u0900-\u097F]", d_hi):
                d_hi = self.dist_canon_hi.get(d_en, self._english_place_to_hindi(d_en, d_en))
            if t_hi and not re.search(r"[\u0900-\u097F]", t_hi):
                t_hi = self._english_place_to_hindi(d_en, t_en or t_hi)
            if v_hi and not re.search(r"[\u0900-\u097F]", v_hi):
                v_hi = self._english_place_to_hindi(d_en, v_en or v_hi)

            # 5. Panchayat from LGD
            gp_en, gp_hi = "", ""
            if v_en and d_en:
                if t_en:
                    gp_en = self.lgd["gp_by_dist_sd_vill"].get(f"{d_en.lower()}|{t_en.lower()}|{v_en.lower()}", "")
                if not gp_en:
                    gp_en = self.lgd["gp_by_dist_vill"].get(f"{d_en.lower()}|{v_en.lower()}", "")
            if gp_en:
                stats["gp_matched"] += 1
                gp_hi = self.en_to_hi_vill.get((d_en.lower(), gp_en.lower()), "") or self._english_place_to_hindi(d_en, gp_en)
                if gp_hi and not re.search(r"[\u0900-\u097F]", gp_hi):
                    gp_hi = self._english_place_to_hindi(d_en, gp_en)

            # 6. Police Station
            ps_raw = (loc.get("Police Station") or "").strip()
            if ac == 45 and ps_raw == "द":
                ps_raw = "दूदू"
            if ps_raw in self.dicts["ps_explicit"]:
                ps_hi, ps_en = self.dicts["ps_explicit"][ps_raw]
                stats["ps_explicit"] += 1
            elif ps_raw:
                ps_hi = clean_hindi_ocr(ps_raw)
                ps_lgd = self._match_lgd_village(d_en, t_en, ps_hi)
                if not ps_lgd:
                    sk_p = self._skel(ps_hi)
                    cand_sd = self.lgd_sd_sk.get(d_en, {}).get(sk_p)
                    if cand_sd and self._vowel_sim(ps_hi, cand_sd) >= 0.78:
                        ps_lgd = cand_sd
                ps_en = ps_lgd or self._translate_text(ps_hi)
                stats["ps_lgd" if ps_lgd else "ps_translit"] += 1
            else:
                ps_hi, ps_en = "", ""
            if ps_hi and not re.search(r"[\u0900-\u097F]", ps_hi):
                ps_hi = self._english_place_to_hindi(d_en, ps_en or ps_hi)

            # 7. Post Office
            po_raw_val = loc.get("Post Office", "")
            if ac == 139 and pt == 142 and str(po_raw_val).strip() == "13":
                po_raw_val = "दूधू"
            po_hi, po_en = self.clean_post_office(d_en, po_raw_val)
            if po_hi and not re.search(r"[\u0900-\u097F]", po_hi):
                po_hi = self._english_place_to_hindi(d_en, po_en or po_hi, is_po=True)

            # 8. Ward
            w_hi, w_en = self.clean_ward(loc.get("Ward", ""), has_gp=bool(gp_en))

            # Build local context hints for Sections & Address
            hints = {}
            if v_hi and v_en and not re.search(r"^\d+$", v_hi):
                hints[clean_hindi_ocr(v_raw)] = v_en
                hints[v_hi] = v_en
            if d_hi and d_en:
                hints[d_hi] = d_en
            if t_hi and t_en:
                hints[t_hi] = t_en

            # 9. Sections & Polling Station Name & Address
            raw_secs_clean = [re.sub(r"[,.;]+$", "", clean_hindi_ocr(s)).strip() for s in (r.get("sections_raw") or [])]
            secs_hi_list = [s for s in raw_secs_clean if s and not re.fullmatch(r"\d+\s*[-–.]*", s)]
            if not secs_hi_list:
                fb_hi = v_hi or d_hi
                fb_en = v_en or d_en
                secs_hi_list = [f"1-{fb_hi}"] if fb_hi else []
                sec_hi = ", ".join(secs_hi_list)
                sec_en = f"1-{fb_en}" if fb_en else ""
            else:
                sec_hi = ", ".join(secs_hi_list)
                sec_en = ", ".join(self._translate_text(s, hints) for s in secs_hi_list)

            # Fix double 'pt - I pt - ...' prefix, missing space after '-', stray border digits, & Hangul stubs
            psn_fixed = re.sub(rf"^(?:{pt}\s*[-–]\s*)?(?:I|l|\|)\s+{pt}\s*[-–]\s*", f"{pt} - ", psn_raw_full)
            psn_fixed = re.sub(rf"^{pt}\s*[-–]\s*", f"{pt} - ", psn_fixed)
            ps_name_hi = re.sub(r"\s+[1-9]$", "", psn_fixed) if not re.search(r"(?:भाग|न\.|नं\.|कक्ष|कमरा|रूम)\s*[1-9]$", psn_fixed) else psn_fixed
            ep_row = ep_by_ac[ac].get(pt, {})
            ep_part = re.sub(r"\s+", " ", (ep_row.get("partName") or "")).strip()
            ep_core_clean = ""
            if ep_part:
                ep_core = re.sub(rf"^{pt}\s*[-–.]\s*", "", ep_part).strip()
                ep_core_clean = smart_title_en(ep_core)
                ps_name_en = f"{pt} - {ep_core_clean}"
                stats["ps_name_ep"] += 1
            else:
                ps_name_en = self._translate_text(ps_name_hi, hints)
                stats["ps_name_translit"] += 1

            ps_hi_core = re.sub(rf"^{pt}\s*[-–]\s*", "", ps_name_hi).strip()
            if (
                not ps_hi_core
                or (ac == 45 and pt == 91)
                or re.search(r"[\u1100-\u11FF\uAC00-\uD7AF\u3130-\u318F\u4E00-\u9FFF\u1780-\u17FF\u0980-\u09FF]", ps_hi_core)
                or (ps_hi_core.isdigit() and ep_core_clean and not re.fullmatch(rf"{re.escape(ps_hi_core)}", ep_core_clean))
                or (len(ps_hi_core) <= 3 and ep_core_clean and not re.search(r"[\u0900-\u097F]{2,}", ps_hi_core))
            ):
                if ep_core_clean:
                    ps_name_hi = f"{pt} - {self._english_place_to_hindi(d_en, ep_core_clean)}"
                elif v_hi:
                    ps_name_hi = f"{pt} - {v_hi}"
                else:
                    ps_name_hi = str(pt)

            ps_addr_hi = clean_hindi_ocr(r.get("ps_address_raw") or "")
            ps_addr_en = self._translate_text(ps_addr_hi, hints)

            row = {
                "Parliamentary Constituency": pc,
                "Parliamentary Constituency Name": pc_en,
                "Parliamentary Constituency_hindi": pc_hi,
                "Assembly Constituency": ac,
                "Assembly Constituency Name": ac_en,
                "Assembly Constituency Name_hindi": ac_hi,
                "Part Number": pt,
                "Year of Revision": r.get("year_of_revision", "2026"),
                "Qualifying Date": r.get("qualifying_date", "01-01-2026"),
                "Type of Revision": r.get("type_of_revision", "Special Intensive Revision 2026"),
                "Date of Publication": r.get("date_of_publication", "21-02-2026"),
                "Identification of Electoral Roll": r.get("identification_of_roll", "Integrated Final Electoral Roll of Special Intensive Revision 2026 (incorporating all supplements)"),
                "Sections/Wards Covered in this Part": sec_en,
                "Sections/Wards Covered in this Part_hindi": sec_hi,
                "Main Town or Village": v_en,
                "Main Town or Village_hindi": v_hi,
                "Ward": w_en,
                "Ward_hindi": w_hi,
                "Post Office": po_en,
                "Post Office_hindi": po_hi,
                "Police Station": ps_en,
                "Police Station_hindi": ps_hi,
                "Panchayat": gp_en,
                "Panchayat_hindi": gp_hi,
                "Tehsil": t_en,
                "Tehsil_hindi": t_hi,
                "District": d_en,
                "District_hindi": d_hi,
                "PIN Code": (loc.get("PIN Code") or "").strip(),
                "Polling Station Name": ps_name_en,
                "Polling Station Name_hindi": ps_name_hi,
                "Polling Station Address": ps_addr_en,
                "Polling Station Address_hindi": ps_addr_hi,
                "Special Status of Polling Station": r.get("special_status", "General"),
                "Number of Auxiliary Polling Stations": int(r.get("auxiliary_booths", 0)),
                "Voter Serial Number (Starting)": int(r.get("serial_start", 1)),
                "Voter Serial Number (Ending)": int(r.get("serial_end", 0)),
                "Number of Male Voters": int(r.get("male_voters", 0)),
                "Number of Female Voters": int(r.get("female_voters", 0)),
                "Number of Third Gender Voters": int(r.get("third_gender_voters", 0)),
                "Total Number of Voters": int(r.get("total_voters", 0)),
                "Issuing Authority": "Electoral Registration Officer",
            }
            ordered = {col: row.get(col, "") for col in cfg.csv_columns}
            final_rows.append(ordered)

        print(f"Cleaned {len(final_rows)} rows in {time.time() - t0:.1f}s.", flush=True)
        print("Stats:", dict(stats), flush=True)

        # Run full QA gate!
        t_qa = time.time()
        qa = run_qa_gate(final_rows, cfg)
        print(f"QA Gate finished in {time.time() - t_qa:.1f}s.", flush=True)
        flag_types = collections.Counter(fl["check"] for fl in qa["flags"])
        print(f"QA Gate: checked={qa['rows_checked']}, total_flags={qa['flag_count']}")
        print("QA breakdown:", dict(flag_types))
        for chk in flag_types:
            samps = [fl for fl in qa["flags"] if fl["check"] == chk][:5]
            print(f"  Sample {chk}: {samps}")

        if write_outputs:
            tmp_csv = cfg.csv_path.with_suffix(".csv.tmp")
            with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cfg.csv_columns)
                w.writeheader()
                w.writerows(final_rows)
            tmp_csv.replace(cfg.csv_path)
            print(f"Wrote CSV: {cfg.csv_path} ({cfg.csv_path.stat().st_size} bytes)")

            tmp_qa = cfg.qa_report_path.with_suffix(".csv.tmp")
            with tmp_qa.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["ac_no", "part_no", "check", "detail"])
                w.writeheader()
                w.writerows(qa["flags"])
            tmp_qa.replace(cfg.qa_report_path)
            print(f"Wrote QA Report: {cfg.qa_report_path}")

            total_xl = rebuild_excel_from_csv(cfg)
            print(f"Rebuilt 3-sheet Excel ({total_xl} rows): {cfg.xlsx_path} ({cfg.xlsx_path.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run cleaner + QA without writing final CSV/Excel")
    parser.add_argument("--build", action="store_true", help="Write RJ_Booth_Data.csv, RJ_QA_Report.csv, RJ_Booth_Details_DB.xlsx")
    args = parser.parse_args()
    cleaner = RJZeroCostCleaner()
    cleaner.run_full_state(write_outputs=bool(args.build))


if __name__ == "__main__":
    main()
