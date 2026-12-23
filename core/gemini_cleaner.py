import csv
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from .config_loader import PIPELINE_ROOT, StateConfig, get_gemini_api_key
from .layout_parser import normalize_digits
from .ocr_router import SCRIPT_UNICODE_RANGES

try:
    from indic_transliteration import sanscript
except ImportError:
    sanscript = None

LOOKUPS_DIR = PIPELINE_ROOT / "lookups"
GLOSSARIES_DIR = PIPELINE_ROOT / "glossaries"

# Paid-tier Gemini 2.5 Flash-Lite rates per 1M tokens (USD)
INPUT_USD_PER_1M = 0.10
OUTPUT_USD_PER_1M = 0.40

_SANSCRIPT_MAP = {
    "hi": getattr(sanscript, "DEVANAGARI", None) if sanscript else None,
    "mr": getattr(sanscript, "DEVANAGARI", None) if sanscript else None,
    "pa": getattr(sanscript, "GURMUKHI", None) if sanscript else None,
    "or": getattr(sanscript, "ORIYA", None) if sanscript else None,
    "ml": getattr(sanscript, "MALAYALAM", None) if sanscript else None,
    "kn": getattr(sanscript, "KANNADA", None) if sanscript else None,
    "ta": getattr(sanscript, "TAMIL", None) if sanscript else None,
    "te": getattr(sanscript, "TELUGU", None) if sanscript else None,
    "gu": getattr(sanscript, "GUJARATI", None) if sanscript else None,
    "bn": getattr(sanscript, "BENGALI", None) if sanscript else None,
}

_HEADER_NOISE_RE = re.compile(
    r"(^|\s)(2\.\s*Details\s*of\s*part|No\.\s*and\s*name\s*of\s*sections|3\.\s*Polling\s*station\s*details|"
    r"No\.\s*and\s*Name\s*of\s*Polling\s*Station|Address\s*of\s*Polling\s*Station|4\.\s*Number\s*of\s*(voters|electors)|"
    r"অংশের\s*ভাগ\s*নং\s*ও\s*নাম|2\.\s*অংশ\s*ও\s*নির্বাচনী|3\.\s*ভোট\s*গ্রহন\s*কেন্দ্রের|"
    r"ভোট\s*গ্রহন\s*কেন্দ্রের\s*নং,?\s*নাম\s*:?|ভোট\s*গ্রহন\s*কেন্দ্রের\s*ঠিকানা\s*:?|4\.\s*নির্বাচকের\s*সংখ্যা\s*:?|"
    r"প্রধান\s*শহর/গ্রাম|মূল\s*গ্রাম|ভাগমা\s*खण्ड|मुख्य\s*शहर\s*वा\s*गाउँ)\s*:?\s*",
    re.I,
)


class BudgetLimitExceeded(RuntimeError):
    """Raised when cumulative Gemini API spend reaches the user-approved threshold."""


class BudgetTracker:
    """Thread-safe cumulative token and USD spend guard for Gemini API calls."""

    def __init__(self, log_path: Path, max_budget_usd: float):
        self.log_path = log_path
        self.max_budget = float(max_budget_usd or 0.0)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost_usd = 0.0
        if log_path.exists():
            try:
                with log_path.open("r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        self.total_prompt_tokens += int(row.get("prompt_tokens") or 0)
                        self.total_completion_tokens += int(row.get("completion_tokens") or 0)
                        self.total_cost_usd += float(row.get("batch_cost_usd") or 0.0)
            except Exception:
                pass

    def ensure_within_budget(self) -> None:
        if self.max_budget > 0 and self.total_cost_usd >= self.max_budget:
            raise BudgetLimitExceeded(
                f"API budget threshold reached: spent ${self.total_cost_usd:.5f} >= limit ${self.max_budget:.2f}"
            )

    def record(self, ac_num: int, stage: str, p_tokens: int, c_tokens: int) -> None:
        cost = (p_tokens * INPUT_USD_PER_1M + c_tokens * OUTPUT_USD_PER_1M) / 1_000_000.0
        self.total_prompt_tokens += int(p_tokens)
        self.total_completion_tokens += int(c_tokens)
        self.total_cost_usd += cost

        write_hdr = not self.log_path.exists()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["timestamp", "ac_no", "stage", "prompt_tokens", "completion_tokens", "batch_cost_usd", "cumulative_cost_usd", "max_budget_usd"])
            w.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                ac_num,
                stage,
                int(p_tokens),
                int(c_tokens),
                f"{cost:.6f}",
                f"{self.total_cost_usd:.6f}",
                f"{self.max_budget:.2f}",
            ])

        print(f"  [API Cost] AC {ac_num} ({stage}) +{p_tokens}in/+{c_tokens}out (${cost:.5f}) | Cumulative: ${self.total_cost_usd:.5f} / ${self.max_budget:.2f}")
        self.ensure_within_budget()


def load_glossaries(language: str) -> Tuple[Dict, Dict]:
    """Load shared booth rules + language-specific loanword rules from pipeline/glossaries/."""
    common_path = GLOSSARIES_DIR / "common_booth_rules.json"
    lang_path = GLOSSARIES_DIR / f"{language.lower()}_loanwords.json"
    common = json.loads(common_path.read_text(encoding="utf-8")) if common_path.exists() else {}
    lang_glossary = json.loads(lang_path.read_text(encoding="utf-8")) if lang_path.exists() else {}
    return common, lang_glossary


def load_independent_lookup(language: str) -> Dict[str, str]:
    """Load the booth-pipeline-only transliteration lookup for a language."""
    LOOKUPS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOOKUPS_DIR / f"{language.lower()}_translit_lookup.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_independent_lookup(language: str, lookup: Dict[str, str]) -> Path:
    LOOKUPS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOOKUPS_DIR / f"{language.lower()}_translit_lookup.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(lookup, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)
    return p


def load_clean_cache(state_abb: str) -> Dict[str, Dict[str, str]]:
    LOOKUPS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOOKUPS_DIR / f"{state_abb.lower()}_clean_cache.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_clean_cache(state_abb: str, cache: Dict[str, Dict[str, str]]) -> Path:
    LOOKUPS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOOKUPS_DIR / f"{state_abb.lower()}_clean_cache.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)
    return p


def load_eroll_params(cfg: StateConfig, ac_num: int) -> Dict[int, Dict[str, str]]:
    """Load official ECI eroll_params reference for an AC if configured."""
    p = cfg.resolve_eroll_params_path()
    if p is None:
        return {}
    out: Dict[int, Dict[str, str]] = {}
    with p.open("r", encoding="utf-8-sig", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                ac = int(row.get("acNumber") or row.get("ac_no") or 0)
                if ac != ac_num:
                    continue
                pt = int(row.get("partNumber") or row.get("booth_no") or 0)
                if pt > 0:
                    out[pt] = row
            except ValueError:
                continue
    return out


def _contains_indic(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        for _lang, start, end in SCRIPT_UNICODE_RANGES:
            if start <= cp <= end:
                return True
    return False


def _strip_indic(text: str) -> str:
    chars = []
    for ch in text:
        cp = ord(ch)
        if any(start <= cp <= end for _l, start, end in SCRIPT_UNICODE_RANGES):
            continue
        chars.append(ch)
    return "".join(chars)


def _strip_code_fences(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _decode_first_json_object(raw: str) -> Dict:
    """Decode the first valid JSON object even if the model appends extra trailing text."""
    s = _strip_code_fences(raw)
    idx = s.find("{")
    if idx < 0:
        raise ValueError("No JSON object found in model output")
    obj, _ = json.JSONDecoder().raw_decode(s[idx:])
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON value is not a dict")
    return obj


_SEC_SEG_RE = re.compile(r"(?:^|,\s*)(?=\d+\s*[-–.])")


def _split_section_segments(sec_str: str) -> List[Tuple[str, str]]:
    """Split '1-A, 2-B' into [('1-', 'A'), ('2-', 'B')] so prefixes stay intact & segments deduplicate."""
    if not sec_str:
        return []
    parts = [p.strip() for p in _SEC_SEG_RE.split(sec_str.strip()) if p.strip()]
    out: List[Tuple[str, str]] = []
    for p in parts:
        m = re.match(r"^(\d+\s*[-–.])\s*(.+)$", p)
        if m:
            pref = re.sub(r"\s+", "", normalize_digits(m.group(1)))
            if pref.endswith("."):
                pref = pref[:-1] + "-"
            out.append((pref, _preclean_raw_field(m.group(2))))
        else:
            out.append(("", _preclean_raw_field(p)))
    return [(pref, body) for pref, body in out if body]


_PART_SUF_RE = re.compile(
    r"\s*\((?:অংশ|ভাগ|Part)\s*[-–:]?\s*(\d+)\)\s*$|"
    r"\s*\(\s*(অংশ|সম্পূর্ণ|সম্ূর্ণ|সম্পূ্ণ|আংশিক|(?:উত্তর|দক্ষিণ|পূর্ব|পশ্চিম|মধ্য)\s*অংশ)\s*\)\s*$",
    re.I,
)

_DIR_EN_MAP = {
    "অংশ": "Part",
    "আংশিক": "Part",
    "সম্পূর্ণ": "Full",
    "সম্ূর্ণ": "Full",
    "সম্পূ্ণ": "Full",
    "উত্তর অংশ": "North Part",
    "দক্ষিণ অংশ": "South Part",
    "পূর্ব অংশ": "East Part",
    "পশ্চিম অংশ": "West Part",
    "মধ্য অংশ": "Middle Part",
}

_BN_TYPO_REPAIRS = (
    (re.compile(r"(?<!\S)[সক]?ক্ক[ুূ]ল(?=\s|,|$)|(?<!\S)ক?স্ক[ুূ]ল(?=\s|,|$)"), "স্কুল"),
    (re.compile(r"প্রা[ঃ:]?\s*[কক্ক্ল]{1,2}[ুূ]ল"), "প্রাঃ স্কুল"),
    (re.compile(r"প্(?:ান|ন্যান|লযান)"), "প্ল্যান"),
    (re.compile(r"\b(?:ন্টেট|ষ্টেট|স্টেট)\s*(?:প্লান|প্ল্যান)"), "স্টেট প্ল্যান"),
    (re.compile(r"\b(?:ন্টেট|ষ্টেট)\b"), "স্টেট"),
    (re.compile(r"\bএইভে[ভড]\b"), "এইডেড"),
    (re.compile(r"\bপন্চিম\b"), "পশ্চিম"),
    (re.compile(r"\bসেকম্ডারী\b"), "সেকেন্ডারী"),
    (re.compile(r"\bশহরাঞ্ল\b"), "শহরাঞ্চল"),
    (re.compile(r"\bব্वক\b"), "ব্লক"),
    (re.compile(r"\bসম্[ূু]র্ণ|\bসম্পূ্ণ"), "সম্পূর্ণ"),
    (re.compile(r"\bসিদ্েশরী\b"), "সিদ্ধেশ্বরী"),
    (re.compile(r"\bমেথলীগঞ্জ\b"), "মেখলীগঞ্জ"),
    (re.compile(r"\bরম\s*নং"), "রুম নং"),
)

_ML_TYPO_REPAIRS = (
    (re.compile(r"ഹൈ(?:സ്കൂൾ|സ്തുൾ|സ്തുള്|സ്തക്കൂൾ|സ്തക്കുൾ|സ്തൂൾ|സ്ൂൾ|സ്തക്കൾ|സ്കൂള്|സ്കൂല്)"), "ഹൈസ്കൂൾ"),
    (re.compile(r"(?:പ്രൈമറി|സെക്കണ്ടറി|സെക്കൻ്ററി|സെക്കൻററി)\s*(?:സ്തക്കൂൾ|സ്തക്കുൾ|സ്തക്കുള്|സ്തൂൾ|സ്തൂള്|സ്തൂല്|സ്ൂൾ|സ്ൂള്|സ്ൂല്|സ്തുൾ|സ്തുള്)"), lambda m: re.split(r"\s*(?:സ്)", m.group(0), maxsplit=1)[0] + " സ്കൂൾ"),
    (re.compile(r"(?:സ്തക്കൂൾ|സ്തക്കുൾ|സ്തക്കുള്|സ്തൂൾ|സ്തൂള്|സ്തൂല്|സ്ൂൾ|സ്ൂള്|സ്ൂല്|സ്തുൾ|സ്തുള്)(?=\s|,|\(|$)"), "സ്കൂൾ"),
    (re.compile(r"സാം(?:സ്ത|സ്)ാരിക"), "സാംസ്കാരിക"),
    (re.compile(r"ഗവൺമ(?:ൻറ്|ൻ്റ്|ന്റ്|െൻറ്)"), "ഗവൺമെന്റ്"),
    (re.compile(r"കേന്രീയ"), "കേന്ദ്രീയ"),
)

_ROOM_ONLY_RE = re.compile(
    r"^\(?\s*(?:কক্ষ|রুম)\s*(?:নং|নং\.|নম্বর|no\.?)?\s*[-–:.]?\s*([0-9০-৯]+[A-Za-z]?)\s*\)?$",
    re.I,
)


def _repair_indic_ocr_typos(val: str, eff_lang: str) -> str:
    if not val:
        return val
    repairs = _BN_TYPO_REPAIRS if eff_lang == "bn" else (_ML_TYPO_REPAIRS if eff_lang == "ml" else None)
    if not repairs:
        return val
    s = val
    for pat, repl in repairs:
        s = pat.sub(repl, s)
    return re.sub(r"\s+", " ", s).strip()


def _split_part_suffix(val: str) -> Tuple[str, str, str]:
    """Split trailing '(অংশ-1)' / '(সম্পূর্ণ)' / '(উত্তর অংশ)' so bases share cache & English suffix is exact."""
    m = _PART_SUF_RE.search(val or "")
    if not m:
        return val, "", ""
    raw_suf = m.group(0).strip()
    if m.group(1):
        en_suf = f" (Part-{normalize_digits(m.group(1))})"
        reg_suf = raw_suf
    else:
        key = re.sub(r"\s+", " ", (m.group(2) or "").strip())
        en_lbl = _DIR_EN_MAP.get(key, "Part")
        reg_lbl = "সম্পূর্ণ" if en_lbl == "Full" else key
        reg_suf = f"({reg_lbl})"
        en_suf = f" ({en_lbl})"
    return val[:m.start()].strip(), reg_suf, en_suf


def _preclean_raw_field(val: str) -> str:
    if not val:
        return ""
    s = _HEADER_NOISE_RE.sub(" ", str(val))
    s = re.sub(r"^(?:Section\s*Number\s*and\s*Name|പ്രദേശത്തിന്റെ\s*നമ്പറും\s*പേരും)[,\s:.-]*", "", s, flags=re.I)
    s = re.sub(r"^[:\-\s•◦?!।ঃः*‡†¹²³\u00b2\u00b3\u00b9]+|[:\-\s•◦।ঃः*‡†]+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return "" if s in (":", "-", "–", ".", "()") else s


def call_gemini_text_json(
    prompt: str,
    system_instruction: str,
    model: str,
    api_key: str,
    timeout: int = 90,
    budget_tracker: Optional[BudgetTracker] = None,
    ac_num: int = 0,
    stage: str = "clean",
) -> Optional[Dict]:
    """Call Google AI Studio or OpenRouter chat-completions REST endpoint with JSON output & budget tracking."""
    if budget_tracker is not None:
        budget_tracker.ensure_within_budget()

    is_openrouter = api_key.startswith("sk-or-")
    if is_openrouter:
        or_model = model if "/" in model else f"google/{model}"
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Connection": "close"}
        payload = {
            "model": or_model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        }
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "Connection": "close", "x-goog-api-key": api_key}
        payload = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096, "responseMimeType": "application/json"},
        }

    hard_limit = float(timeout or 35.0)
    req_timeout = (10, max(20, int(hard_limit)))
    provider_label = "OpenRouter" if is_openrouter else "Gemini"
    for attempt in range(4):
        resp = None
        try:
            t_req = time.monotonic()
            resp = requests.post(url, headers=headers, json=payload, timeout=req_timeout, stream=True)
            chunks = []
            for ch in resp.iter_content(chunk_size=8192):
                if ch:
                    chunks.append(ch)
                if time.monotonic() - t_req > hard_limit:
                    raise TimeoutError(f"{provider_label} wall-clock limit exceeded ({hard_limit:.0f}s)")
            resp._content = b"".join(chunks)
            if resp.status_code == 200:
                data = resp.json()
                if is_openrouter:
                    usage = data.get("usage", {})
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    c_tok = int(usage.get("completion_tokens") or 0)
                    text = data["choices"][0]["message"]["content"]
                else:
                    usage = data.get("usageMetadata", {})
                    p_tok = int(usage.get("promptTokenCount") or 0)
                    c_tok = int(usage.get("candidatesTokenCount") or 0)
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                if budget_tracker is not None and (p_tok > 0 or c_tok > 0):
                    budget_tracker.record(ac_num, stage, p_tok, c_tok)
                try:
                    return _decode_first_json_object(text)
                except ValueError as parse_exc:
                    print(f"  [API Warn] JSON decode error (not retrying full payload): {parse_exc}")
                    return None
            if resp.status_code in (429, 500, 502, 503, 504):
                print(f"  [API Retry {attempt + 1}] HTTP {resp.status_code}", flush=True)
                time.sleep(2 ** attempt)
                continue
            print(f"  [API Warn] HTTP {resp.status_code}: {resp.text[:160]}")
            return None
        except BudgetLimitExceeded:
            raise
        except Exception as exc:
            print(f"  [API Retry {attempt + 1}] {type(exc).__name__}: {exc}", flush=True)
            time.sleep(2 ** attempt)
        finally:
            if resp is not None:
                resp.close()
    return None


def _effective_ac_lang(cfg: StateConfig, ac_num: int) -> str:
    if ac_num in cfg.english_only_acs:
        return "en"
    if ac_num in cfg.devanagari_regional_acs:
        return "hi"
    return cfg.language.lower()


def _phonetic_key_gemini(text: str) -> str:
    s = re.sub(r"^\d+\s*[-–.]\s*", "", normalize_digits(text or "").strip()).lower()
    for a, b in (
        ("government", "govt"), ("primary", ""), ("school", ""), ("aided", ""),
        ("high", ""), ("higher secondary", ""), ("sekendari", ""), ("jr", ""), ("junior", ""),
        ("kku", ""), ("kkul", ""), ("vidyalaya", ""), ("bidyalaya", ""), ("skul", ""),
        ("shasakiya", "govt"), ("prathmik", ""), ("praimari", ""), ("pramari", ""),
        ("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("bh", "b"),
        ("dh", "d"), ("th", "t"), ("jh", "j"), ("w", "v"), ("v", "b"), ("ee", "i"), ("oo", "u"),
    ):
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]", "", s)
    s = re.sub(r"[aeiouyh]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def _passes_phonetic_sanity(reg_val: str, en_val: str, eff_lang: str) -> bool:
    """Catch off-by-one Gemini batch ID shifts in CPU before caching (~0.0001s/item)."""
    if not sanscript or not reg_val or not en_val:
        return True
    scheme = _SANSCRIPT_MAP.get((eff_lang or "").lower())
    if scheme is None:
        return True
    try:
        it = sanscript.transliterate(reg_val, scheme, sanscript.ITRANS)
    except Exception:
        return True
    s_en = _phonetic_key_gemini(en_val)
    s_nat = _phonetic_key_gemini(it)
    if len(s_en) >= 5 and len(s_nat) >= 5:
        sim = SequenceMatcher(None, s_en, s_nat).ratio()
        if sim < 0.30:
            return False
    return True


def _fuzzy_match_ps_addr_prefix(addr_clean: str, psn_core: str) -> Optional[Tuple[str, str]]:
    """If ps_address starts with psn_core (exact or ~0.85+ OCR variant before first comma), split off head."""
    if not psn_core or not addr_clean:
        return None
    if addr_clean.startswith(psn_core) and (
        addr_clean == psn_core or addr_clean[len(psn_core):len(psn_core) + 1] in (",", " ", "-", "–")
    ):
        tail = addr_clean[len(psn_core):].lstrip(" ,.-–:")
        return (psn_core, _preclean_raw_field(tail))
    if "," in addr_clean:
        head, tail = addr_clean.split(",", 1)
        head_s = _preclean_raw_field(head)
        if head_s and re.findall(r"\d+", normalize_digits(head_s)) == re.findall(r"\d+", normalize_digits(psn_core)):
            if SequenceMatcher(None, head_s, psn_core).ratio() >= 0.85:
                return (psn_core, _preclean_raw_field(tail))
    return None


def clean_ac_booths_with_gemini(
    raw_records: List[Dict],
    cfg: StateConfig,
    ac_num: int,
    eroll_params: Dict[int, Dict[str, str]],
    chunk_size: int = 50,
    budget_tracker: Optional[BudgetTracker] = None,
) -> List[Dict]:
    """
    Deduplicated AC-level OCR Text Cleaner & Transliteration Pairer:
    - Splits sections into (prefix, body) segments and splits ps_address when it starts
      with ps_name (~30% token reduction),
    - Anchors batch JSON keys as '<idx>|<first_word>' and runs CPU ITRANS sanity verification
      so off-by-one Gemini ID shifts cannot poison CSV/DB,
    - Uses compact -> en | [en, fixed_reg] protocol + cross-AC persistent cache.
    """
    eff_lang = _effective_ac_lang(cfg, ac_num)
    has_indic = any(
        _contains_indic(str(v))
        for r in raw_records
        for v in (
            r.get("ac_name", ""), r.get("pc_name", ""),
            r.get("ps_name_raw", ""), r.get("ps_address_raw", ""),
            " ".join(r.get("sections_raw", [])),
            " ".join((r.get("location_raw") or {}).values()),
        )
    )
    proc_lang = cfg.language.lower() if (eff_lang == "en" and has_indic) else eff_lang
    api_key = get_gemini_api_key()

    precleaned: List[Dict] = []
    for r in raw_records:
        cr = dict(r)
        pno = int(r["part_no"])
        cr["_eff_lang"] = proc_lang
        raw_sec = _repair_indic_ocr_typos(_preclean_raw_field(", ".join(r.get("sections_raw", []))), proc_lang)
        cr["_sec_segs"] = _split_section_segments(raw_sec)
        cr["sections_clean"] = raw_sec
        psn = _repair_indic_ocr_typos(_preclean_raw_field(r.get("ps_name_raw", "")), proc_lang)
        psn_core = re.sub(rf"^{pno}\s*[-–]\s*", "", normalize_digits(psn)).strip()
        cr["_psn_core"] = psn_core
        cr["ps_name_clean"] = f"{pno} - {psn_core}" if psn_core else ""
        addr_clean = _repair_indic_ocr_typos(_preclean_raw_field(r.get("ps_address_raw", "")), proc_lang)
        cr["ps_address_clean"] = addr_clean
        cr["_addr_split"] = _fuzzy_match_ps_addr_prefix(addr_clean, psn_core)
        loc_cleaned = {}
        for k, v in r.get("location_raw", {}).items():
            vc = _repair_indic_ocr_typos(_preclean_raw_field(v), proc_lang)
            if k.lower().replace(".", "").strip() not in ("pin code", "pincode", "ward", "ward no", "ward no."):
                vc = re.sub(r"^(?:\d|I)\s+(?!(?:[Nn]o\b|নং\b))(?=[^\d])", "", vc).strip()
            loc_cleaned[k] = vc
        cr["location_clean"] = loc_cleaned
        cr["ac_name_clean"] = _repair_indic_ocr_typos(_preclean_raw_field(r.get("ac_name", "")), proc_lang)
        cr["pc_name_clean"] = _repair_indic_ocr_typos(_preclean_raw_field(r.get("pc_name", "")), proc_lang)
        precleaned.append(cr)

    if not api_key or not cfg.use_gemini_cleaning or (eff_lang == "en" and not has_indic):
        return precleaned

    eff_lang = proc_lang
    cache = load_clean_cache(cfg.state_abb)
    common_rules, lang_glossary = load_glossaries(eff_lang)
    prompt_rules = "; ".join(common_rules.get("prompt_rules", []))
    vocab_hint = json.dumps(lang_glossary.get("token_vocab", {}), ensure_ascii=False)

    unseen_items: List[Tuple[str, str]] = []  # (cache_key, raw_val)
    seen_keys = set()

    def _ck(val: str) -> str:
        return f"{eff_lang}||{val}"

    def _add_candidate(val: str) -> None:
        if not val or not _contains_indic(val):
            return
        ck = _ck(val)
        if ck not in cache and ck not in seen_keys:
            seen_keys.add(ck)
            unseen_items.append((ck, val))

    for cr in precleaned:
        _add_candidate(cr["ac_name_clean"])
        _add_candidate(cr["pc_name_clean"])
        for _pref, seg_body in cr["_sec_segs"]:
            base_body, _rs, _es = _split_part_suffix(seg_body)
            _add_candidate(base_body)
        _add_candidate(cr["_psn_core"])
        if cr["_addr_split"] is not None:
            for part in cr["_addr_split"][1].split(","):
                p_cl = _preclean_raw_field(part)
                if p_cl and not _ROOM_ONLY_RE.match(p_cl):
                    _add_candidate(p_cl)
        else:
            _add_candidate(cr["ps_address_clean"])
        for k, v in cr["location_clean"].items():
            if k.lower().replace(".", "").strip() not in ("pin code", "pincode"):
                _add_candidate(v)

    if unseen_items:
        script_name = {
            "bn": "Bengali", "ml": "Malayalam", "hi": "Devanagari", "mr": "Devanagari",
            "pa": "Gurmukhi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
            "or": "Odia", "gu": "Gujarati",
        }.get(eff_lang, "Devanagari")
        system_instruction = (
            f"Indian Electoral Roll OCR cleaner & transliterator ({cfg.state_name}, script={script_name}).\n"
            f"Map each id->raw string in input 'items' to either:\n"
            f"  1) a STRING \"<en>\" when raw has NO OCR/script typo (most items), OR\n"
            f"  2) a 2-ITEM ARRAY [\"<en>\", \"<fixed_reg>\"] ONLY when raw has an OCR conjunct/spelling typo "
            f"(e.g. ক্কুল->স্কুল, শহরাঞ্ল->শহরাঞ্চল, ব্वক->ব্লক, রম->রুম, സ്തൂൾ->സ്കൂൾ, ചൊക്കി->ചൊക്ലി), wrong Indic script, or leaked header text.\n"
            f"Rules for '<en>': STRICTLY plain 26-letter English ASCII A-Z, digits 0-9, and standard ASCII punctuation ONLY — "
            f"NEVER output Unicode diacritics (e.g. NEVER ā, ī, ū, ē, ō, ṇ, ṭ, ḍ, ṅ, ñ, ṟ, ḻ, ṁ, ś; write Neerchal NOT Nīrcāl, Chengala NOT Cheṅgala, Munderi NOT Muṇḍēri). "
            f"Use official Indian Postal / Census / Govt English place spellings for villages, post offices, police stations, blocks, and districts; standardize loanwords "
            f"(Primary School, High School, F.P. School, Govt., Aided, Room No., Colony, Block, Sector); "
            f"NEVER drop trailing room numbers, road names, or village suffixes.\n"
            f"Rules for '<fixed_reg>': strictly {script_name} script (keep existing ASCII numbers like 165 and non-Indic names untouched), NEVER translate to English or drop trailing words.\n"
            f"Glossary: {vocab_hint}\n{prompt_rules}\n"
            f"Return STRICT JSON: {{\"items\": {{\"<id>\": \"<en>\" or [\"<en>\", \"<fixed_reg>\"]}}}}"
        )

        def _anchor_key(idx: int, raw: str) -> str:
            first_w = re.split(r"[\s,(\-]+", raw.strip())[0][:12]
            return f"{idx}|{first_w}"

        def _process_batch(batch_items: List[Tuple[str, str]], retry_depth: int = 0) -> None:
            if not batch_items:
                return
            payload = {_anchor_key(idx, raw): raw for idx, (_ck_k, raw) in enumerate(batch_items)}
            user_prompt = json.dumps({"items": payload}, ensure_ascii=False)
            res = call_gemini_text_json(
                user_prompt, system_instruction, cfg.gemini_model, api_key,
                timeout=120, budget_tracker=budget_tracker, ac_num=ac_num, stage="dedup_clean",
            )
            items_out = res.get("items") if isinstance(res, dict) else None
            if not isinstance(items_out, dict):
                if len(batch_items) > 15 and retry_depth < 2:
                    mid = len(batch_items) // 2
                    _process_batch(batch_items[:mid], retry_depth + 1)
                    _process_batch(batch_items[mid:], retry_depth + 1)
                return
            rejected: List[Tuple[str, str]] = []
            for idx, (ck_k, raw) in enumerate(batch_items):
                akey = _anchor_key(idx, raw)
                entry = items_out.get(akey)
                if entry is None:
                    entry = items_out.get(str(idx))
                reg_v = raw
                en_v = ""
                if isinstance(entry, str):
                    en_v = _preclean_raw_field(entry)
                elif isinstance(entry, list) and len(entry) >= 1:
                    en_v = _preclean_raw_field(str(entry[0]))
                    if len(entry) >= 2 and isinstance(entry[1], str):
                        cand_reg = _preclean_raw_field(entry[1])
                        if cand_reg:
                            reg_v = cand_reg
                elif isinstance(entry, dict):
                    reg_v = _preclean_raw_field(entry.get("reg") or "") or raw
                    en_v = _preclean_raw_field(entry.get("en") or "")
                if en_v and not _contains_indic(en_v):
                    if _passes_phonetic_sanity(reg_v, en_v, eff_lang):
                        cache[ck_k] = {"reg": reg_v, "en": en_v}
                    elif retry_depth == 0:
                        rejected.append((ck_k, raw))
            save_clean_cache(cfg.state_abb, cache)
            # Re-run any rejected drifted items in tiny batches of <= 10 cleanly
            if rejected and retry_depth == 0:
                for j in range(0, len(rejected), 10):
                    _process_batch(rejected[j:j + 10], retry_depth=1)

        for i in range(0, len(unseen_items), chunk_size):
            _process_batch(unseen_items[i:i + chunk_size])

    # Apply cleaned reg + en back to precleaned records
    for cr in precleaned:
        pno = int(cr["part_no"])
        cr["_en_map"] = {}

        def _resolve(raw: str) -> Tuple[str, str]:
            if not raw:
                return "", ""
            hit = cache.get(_ck(raw))
            if hit:
                return hit["reg"], hit["en"]
            return raw, ""

        cr["ac_name_clean"], cr["_en_map"]["ac_name"] = _resolve(cr["ac_name_clean"])
        cr["pc_name_clean"], cr["_en_map"]["pc_name"] = _resolve(cr["pc_name_clean"])

        sec_reg_parts, sec_en_parts = [], []
        for pref, seg_body in cr["_sec_segs"]:
            base_body, reg_suf, en_suf = _split_part_suffix(seg_body)
            s_reg, s_en = _resolve(base_body)
            if reg_suf:
                sec_reg_parts.append(f"{pref}{s_reg} {reg_suf}".strip())
                sec_en_parts.append(f"{pref}{s_en}{en_suf}" if s_en else "")
            else:
                sec_reg_parts.append(f"{pref}{s_reg}")
                sec_en_parts.append(f"{pref}{s_en}" if s_en else "")
        if cr["_sec_segs"]:
            cr["sections_clean"] = ", ".join(sec_reg_parts)
            cr["_en_map"]["sections"] = ", ".join(p for p in sec_en_parts if p) if all(sec_en_parts) else ""
        else:
            cr["_en_map"]["sections"] = ""

        ps_reg, ps_en = _resolve(cr["_psn_core"])
        cr["ps_name_clean"] = f"{pno} - {ps_reg}" if ps_reg else ""
        cr["_en_map"]["ps_name"] = f"{pno} - {ps_en}" if ps_en else ""
        if cr["_addr_split"] is not None:
            head_raw, tail_raw = cr["_addr_split"]
            h_reg, h_en = _resolve(head_raw)
            t_reg_parts, t_en_parts = [], []
            for part in (tail_raw.split(",") if tail_raw else []):
                p_cl = _preclean_raw_field(part)
                if not p_cl:
                    continue
                m_rm = _ROOM_ONLY_RE.match(p_cl)
                if m_rm:
                    rno = normalize_digits(m_rm.group(1))
                    t_reg_parts.append(p_cl)
                    t_en_parts.append(f"Room No. {rno}")
                else:
                    pr, pe = _resolve(p_cl)
                    t_reg_parts.append(pr)
                    t_en_parts.append(pe)
            cr["ps_address_clean"] = ", ".join([h_reg] + t_reg_parts) if t_reg_parts else h_reg
            if h_en and all(t_en_parts):
                cr["_en_map"]["ps_address"] = ", ".join([h_en] + t_en_parts) if t_en_parts else h_en
            else:
                cr["_en_map"]["ps_address"] = ""
        else:
            cr["ps_address_clean"], cr["_en_map"]["ps_address"] = _resolve(cr["ps_address_clean"])
        new_loc = {}
        en_loc = {}
        for k, v in cr["location_clean"].items():
            if k.lower().replace(".", "").strip() in ("pin code", "pincode"):
                new_loc[k] = normalize_digits(v)
                en_loc[k] = normalize_digits(v)
            else:
                lreg, len_v = _resolve(v)
                new_loc[k] = lreg
                en_loc[k] = len_v
        cr["location_clean"] = new_loc
        cr["_en_map"]["location"] = en_loc

    return precleaned


def extract_unique_indic_tokens(texts: List[str]) -> List[str]:
    seen = set()
    for txt in texts:
        if not txt:
            continue
        for tok in re.split(r"[\s,;()/:\-]+", txt):
            t = tok.strip(" .।:-•◦")
            if t and _contains_indic(t) and not t.isdigit():
                seen.add(t)
    return sorted(seen)


def transliterate_unseen_tokens_with_gemini(
    unseen_tokens: List[str],
    language: str,
    model: str,
    api_key: str,
    batch_size: int = 150,
    budget_tracker: Optional[BudgetTracker] = None,
    ac_num: int = 0,
) -> Dict[str, str]:
    """Send ONLY unseen tokens to Gemini and return {token: english_transliteration}."""
    if not unseen_tokens or not api_key:
        return {}
    common_rules, lang_glossary = load_glossaries(language)
    vocab_hint = json.dumps(lang_glossary.get("token_vocab", {}), ensure_ascii=False)
    rules_hint = "\n".join(f"- {r}" for r in common_rules.get("prompt_rules", []))
    system_instruction = (
        f"You are an expert {language}-to-English transliteration engine for Indian electoral booth data.\n"
        f"Glossary hints: {vocab_hint}\nRules:\n{rules_hint}\n"
        "Return ONLY a JSON object mapping each input token string to its pure Latin English transliteration."
    )

    mapped: Dict[str, str] = {}
    for i in range(0, len(unseen_tokens), batch_size):
        chunk = unseen_tokens[i:i + batch_size]
        prompt = json.dumps({"tokens": chunk}, ensure_ascii=False)
        res = call_gemini_text_json(
            prompt, system_instruction, model, api_key, timeout=90,
            budget_tracker=budget_tracker, ac_num=ac_num, stage="token_fallback",
        )
        if isinstance(res, dict):
            for k, v in res.items():
                if isinstance(k, str) and isinstance(v, str) and v.strip() and not _contains_indic(v):
                    mapped[k] = v.strip()
    return mapped


def apply_glossary_and_lookup(
    text: str,
    language: str,
    lookup: Dict[str, str],
    lang_glossary: Dict,
) -> str:
    """Apply phrase loanword rules, token lookup, and sanscript fallback cleanly."""
    if not text:
        return ""
    s = normalize_digits(str(text).strip())
    for pat, repl in lang_glossary.get("phrase_rules", []):
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)

    token_vocab = lang_glossary.get("token_vocab", {})
    parts = re.split(r"(\s+|,|-|\(|\)|\.|/|;|:)", s)
    out = []
    scheme = _SANSCRIPT_MAP.get(language.lower())

    for part in parts:
        stripped = part.strip(" .।:-•◦")
        if stripped and _contains_indic(stripped):
            if stripped in token_vocab:
                out.append(part.replace(stripped, token_vocab[stripped]))
            elif stripped in lookup:
                out.append(part.replace(stripped, lookup[stripped]))
            elif sanscript and scheme is not None:
                tr = sanscript.transliterate(stripped, scheme, sanscript.ITRANS).title()
                tr = re.sub(r"[~^]", "", tr)
                out.append(part.replace(stripped, tr))
            else:
                out.append(_strip_indic(part))
        else:
            out.append(part)

    joined = "".join(out)
    for pat, repl in lang_glossary.get("phrase_rules", []):
        if pat.isascii():
            joined = re.sub(pat, repl, joined, flags=re.IGNORECASE)

    joined = _strip_indic(joined)
    joined = re.sub(r"\s+", " ", joined).strip(" ,.-_–•:")
    return joined


_EP_STRIP_DIRS = {
    "north", "south", "east", "west", "northern", "southern", "eastern", "western",
    "middle", "central", "main", "old", "new", "portion", "side", "part", "room",
    "building", "block", "wing", "floor", "ground", "first", "second", "no", "the",
    "and", "of", "for", "at", "in", "near", "opp", "opposite", "nr", "bldg", "rm",
}
_EP_STRIP_INST = {
    "govt", "government", "aided", "primary", "school", "high", "higher", "secondary",
    "prathamik", "prathmik", "vidyalaya", "bidyalaya", "vidyalay", "bidyalay", "vidyamandir",
    "lower", "upper", "basic", "junior", "senior", "fps", "fp", "lps", "ups", "hs", "hss",
    "alps", "aups", "glps", "gups", "ghs", "ghss", "gvhss", "jr", "sr", "skul",
}


def _ep_core_skeleton(text: str, lang_hint: Optional[str] = None) -> str:
    s = normalize_digits(text or "")
    if lang_hint and sanscript and _SANSCRIPT_MAP.get(lang_hint.lower()):
        try:
            s = sanscript.transliterate(s, _SANSCRIPT_MAP[lang_hint.lower()], sanscript.ITRANS)
        except Exception:
            pass
    s = re.sub(r"^\d+\s*[-–.]\s*", "", s.lower())
    s = re.sub(r"\([^)]*\)", " ", s)
    toks = [
        t for t in re.sub(r"[^a-z0-9\s]", " ", s).split()
        if len(t) >= 2 and not t.isdigit() and t not in _EP_STRIP_DIRS and t not in _EP_STRIP_INST
    ]
    sk = re.sub(r"[aeiouyh]+", "", "".join(toks))
    for a, b in (
        ("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("bh", "b"),
        ("dh", "d"), ("th", "t"), ("jh", "j"), ("w", "v"), ("v", "b"), ("z", "j"),
    ):
        sk = sk.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", sk)


def _eroll_param_matches_cover(ep_core: str, ocr_en_core: str, reg_raw: str, eff_lang: str) -> bool:
    """Verify official ECI eroll_params partName belongs to this booth (guards shifted ACs)."""
    k_ep = _ep_core_skeleton(ep_core)
    if not k_ep:
        return True
    k_ocr = _ep_core_skeleton(ocr_en_core) if ocr_en_core else _ep_core_skeleton(reg_raw, eff_lang)
    if not k_ocr:
        return True
    if len(k_ep) >= 4 and len(k_ocr) >= 4 and (k_ep in k_ocr or k_ocr in k_ep):
        return True
    return SequenceMatcher(None, k_ep, k_ocr).ratio() >= 0.45


def finalize_ac_records(
    cleaned_records: List[Dict],
    cfg: StateConfig,
    eroll_params: Dict[int, Dict[str, str]],
    budget_tracker: Optional[BudgetTracker] = None,
) -> List[Dict]:
    """
    Build final CSV/DB schema rows:
    - Uses Gemini-cleaned regional + English cache hits first,
    - Prefers official ECI eroll_params English Polling Station Name when phonetically aligned with cover,
    - Falls back cleanly via token lookup + glossary + sanscript ONLY for any unmapped Indic tokens,
    - Never blindly overwrites S3 cover Polling Station Name with renumbered eroll_params,
    - Leaves regional columns blank on English-only ACs and keeps Devanagari intact on Nepali ACs.
    """
    first_ac = int(cleaned_records[0]["ac_no"]) if cleaned_records else 0
    eff_lang = _effective_ac_lang(cfg, first_ac)
    has_indic = any(r.get("_en_map") or _contains_indic(r.get("ac_name_clean", r.get("ac_name", "")) + r.get("ps_name_clean", r.get("ps_name_raw", ""))) for r in cleaned_records)
    fallback_lang = (cleaned_records[0].get("_eff_lang") if cleaned_records else None) or (cfg.language.lower() if (eff_lang == "en" and has_indic) else eff_lang)
    is_regional = (eff_lang != "en") or has_indic
    common_rules, lang_glossary = load_glossaries(fallback_lang if is_regional else cfg.language)
    lookup = load_independent_lookup(fallback_lang) if is_regional else {}

    if is_regional:
        fallback_texts: List[str] = []
        for r in cleaned_records:
            em = r.get("_en_map", {})
            if not em.get("sections") and _contains_indic(r.get("sections_clean", "")):
                fallback_texts.append(r["sections_clean"])
            if not em.get("ps_name") and _contains_indic(r.get("ps_name_clean", "")):
                fallback_texts.append(r["ps_name_clean"])
            if not em.get("ps_address") and _contains_indic(r.get("ps_address_clean", "")):
                fallback_texts.append(r["ps_address_clean"])
            if not em.get("ac_name") and _contains_indic(r.get("ac_name_clean", r.get("ac_name", ""))):
                fallback_texts.append(r.get("ac_name_clean", r.get("ac_name", "")))
            if not em.get("pc_name") and _contains_indic(r.get("pc_name_clean", r.get("pc_name", ""))):
                fallback_texts.append(r.get("pc_name_clean", r.get("pc_name", "")))
            loc_em = em.get("location", {})
            for k, v in r.get("location_clean", r.get("location_raw", {})).items():
                if not loc_em.get(k) and _contains_indic(v):
                    fallback_texts.append(v)

        if fallback_texts:
            unique_tokens = extract_unique_indic_tokens(fallback_texts)
            token_vocab = lang_glossary.get("token_vocab", {})
            unseen = [t for t in unique_tokens if t not in lookup and t not in token_vocab]
            api_key = get_gemini_api_key()
            if unseen and api_key and cfg.use_gemini_cleaning:
                new_entries = transliterate_unseen_tokens_with_gemini(
                    unseen, fallback_lang, cfg.gemini_model, api_key,
                    budget_tracker=budget_tracker, ac_num=first_ac,
                )
                if new_entries:
                    lookup.update(new_entries)
                    save_independent_lookup(fallback_lang, lookup)

    suf = cfg.regional_suffix if (cfg.dual_language and cfg.regional_suffix) else ""
    final_rows: List[Dict] = []

    for r in cleaned_records:
        pno = int(r["part_no"])
        ac_cur = int(r.get("ac_no") or first_ac)
        param_row = eroll_params.get(pno, {})
        em = r.get("_en_map", {})

        sec_reg = r.get("sections_clean", ", ".join(r.get("sections_raw", [])))
        ps_name_reg = r.get("ps_name_clean") or r.get("ps_name_raw") or param_row.get("partName", "")
        ps_addr_reg = r.get("ps_address_clean", r.get("ps_address_raw", ""))
        loc_reg = r.get("location_clean", r.get("location_raw", {}))
        ac_name_reg = r.get("ac_name_clean") or r.get("ac_name", "")
        pc_name_reg = r.get("pc_name_clean") or r.get("pc_name", "")

        def _to_plain_ascii(val: str) -> str:
            if not val:
                return ""
            s = re.sub(r"</?(?:en|bn|hi|reg)>", "", str(val), flags=re.I)
            s = unicodedata.normalize("NFKD", s)
            s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
            s = s.replace("¹", "").replace("²", "").replace("³", "").replace("–", "-").replace("—", "-")
            return re.sub(r"\s+", " ", s).strip()

        def _to_en(val: str, pre_en: str = "") -> str:
            if pre_en and not _contains_indic(pre_en):
                return _to_plain_ascii(pre_en)
            if not val:
                return ""
            if not is_regional:
                cleaned = re.sub(r"\s+", " ", normalize_digits(val)).strip(common_rules.get("strip_leading_trailing_chars", " :.-"))
                return _to_plain_ascii(_strip_indic(cleaned))
            return _to_plain_ascii(apply_glossary_and_lookup(val, fallback_lang, lookup, lang_glossary))

        ocr_ps_en = _to_en(ps_name_reg, em.get("ps_name", ""))
        ep_part_name = _to_plain_ascii(re.sub(r"\s+", " ", (param_row.get("partName") or "")).strip())
        final_ps_en = ocr_ps_en
        if ep_part_name:
            ep_core = re.sub(rf"^{pno}\s*[-–.]\s*", "", normalize_digits(ep_part_name)).strip()
            ocr_core = re.sub(rf"^{pno}\s*[-–.]\s*", "", normalize_digits(ocr_ps_en)).strip()
            ref_reg = ps_name_reg if (ps_name_reg and ps_name_reg != ep_part_name) else ps_addr_reg
            if ep_core and _eroll_param_matches_cover(ep_core, ocr_core, ref_reg, eff_lang):
                final_ps_en = f"{pno} - {ep_core}"

        prev_hdr = getattr(finalize_ac_records, "_prev_hdr", {})
        hdr_vals = {}
        for hk in ("year_of_revision", "qualifying_date", "type_of_revision", "date_of_publication", "identification_of_roll"):
            v = str(r.get(hk) or "").strip()
            if v:
                prev_hdr[hk] = v
            else:
                v = prev_hdr.get(hk, "")
            hdr_vals[hk] = v
        finalize_ac_records._prev_hdr = prev_hdr

        row: Dict = {
            "Parliamentary Constituency": r.get("pc_no", 0),
            "Parliamentary Constituency Name": _to_en(pc_name_reg, em.get("pc_name", "")),
            "Assembly Constituency": ac_cur,
            "Assembly Constituency Name": _to_en(ac_name_reg, em.get("ac_name", "")),
            "Part Number": pno,
            "Year of Revision": hdr_vals["year_of_revision"],
            "Qualifying Date": hdr_vals["qualifying_date"],
            "Type of Revision": hdr_vals["type_of_revision"],
            "Date of Publication": hdr_vals["date_of_publication"],
            "Identification of Electoral Roll": hdr_vals["identification_of_roll"],
            "Sections/Wards Covered in this Part": _to_en(sec_reg, em.get("sections", "")),
            "Polling Station Name": final_ps_en,
            "Polling Station Address": _to_en(ps_addr_reg, em.get("ps_address", "")),
            "Special Status of Polling Station": _to_en(r.get("special_status", "General")) or "General",
            "Number of Auxiliary Polling Stations": int(r.get("auxiliary_booths", 0)),
            "Voter Serial Number (Starting)": int(r.get("serial_start", 1)),
            "Voter Serial Number (Ending)": int(r.get("serial_end", 0)),
            "Number of Male Voters": int(r.get("male_voters", 0)),
            "Number of Female Voters": int(r.get("female_voters", 0)),
            "Number of Third Gender Voters": int(r.get("third_gender_voters", 0)),
            "Total Number of Voters": int(r.get("total_voters", 0)),
            "Issuing Authority": "Electoral Registration Officer",
        }

        keep_blank_reg = (ac_cur in cfg.english_only_acs)
        if suf:
            row[f"Parliamentary Constituency{suf}"] = "" if keep_blank_reg else pc_name_reg
            row[f"Assembly Constituency Name{suf}"] = "" if keep_blank_reg else ac_name_reg
            row[f"Sections/Wards Covered in this Part{suf}"] = "" if keep_blank_reg else sec_reg
            row[f"Polling Station Name{suf}"] = "" if keep_blank_reg else ps_name_reg
            row[f"Polling Station Address{suf}"] = "" if keep_blank_reg else ps_addr_reg

        loc_em = em.get("location", {})
        for lf in cfg.location_fields:
            raw_v = loc_reg.get(lf, "")
            row[lf] = _to_en(raw_v, loc_em.get(lf, ""))
            if suf and lf.lower().replace(".", "").strip() not in ("pin code", "pincode", "ward no"):
                row[f"{lf}{suf}"] = "" if keep_blank_reg else raw_v

        ordered = {col: row.get(col, "") for col in cfg.csv_columns}
        final_rows.append(ordered)

    return final_rows
