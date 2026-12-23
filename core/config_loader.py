import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


PIPELINE_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    if load_dotenv is not None:
        load_dotenv(env_path, override=False)
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


@dataclass
class StateConfig:
    state_abb: str
    state_name: str
    language: str
    dual_language: bool
    regional_suffix: str
    ocr_engine: str
    s3_image_prefix: str
    s3_pdf_prefix: str
    image_filename_regex: str
    ac_range: Tuple[int, int]
    location_fields: List[str]
    mandatory_location_fields: List[str]
    eroll_params_path: str
    use_gemini_cleaning: bool
    gemini_model: str
    include_sqlite: bool
    max_budget_usd: float = 0.0
    english_only_acs: List[int] = field(default_factory=list)
    devanagari_regional_acs: List[int] = field(default_factory=list)
    output_dir: Path = field(init=False)
    images_dir: Path = field(init=False)
    csv_path: Path = field(init=False)
    xlsx_path: Path = field(init=False)
    qa_report_path: Path = field(init=False)
    progress_path: Path = field(init=False)
    raw_ocr_path: Path = field(init=False)

    def __post_init__(self):
        self.state_abb = self.state_abb.upper().strip()
        self.output_dir = PIPELINE_ROOT / "output" / self.state_abb
        self.images_dir = PIPELINE_ROOT / "images" / self.state_abb
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / f"{self.state_abb}_Booth_Data.csv"
        self.xlsx_path = self.output_dir / f"{self.state_abb}_Booth_Details_DB.xlsx"
        self.qa_report_path = self.output_dir / f"{self.state_abb}_QA_Report.csv"
        self.progress_path = self.output_dir / f"{self.state_abb.lower()}_progress.json"
        self.raw_ocr_path = self.output_dir / f"{self.state_abb}_raw_ocr.jsonl"

    @property
    def csv_columns(self) -> List[str]:
        suf = self.regional_suffix if self.dual_language and self.regional_suffix else ""
        cols = [
            "Parliamentary Constituency",
            "Parliamentary Constituency Name",
        ]
        if suf:
            cols.append(f"Parliamentary Constituency{suf}")
        cols.extend(["Assembly Constituency", "Assembly Constituency Name"])
        if suf:
            cols.append(f"Assembly Constituency Name{suf}")
        cols.extend([
            "Part Number",
            "Year of Revision",
            "Qualifying Date",
            "Type of Revision",
            "Date of Publication",
            "Identification of Electoral Roll",
            "Sections/Wards Covered in this Part",
        ])
        if suf:
            cols.append(f"Sections/Wards Covered in this Part{suf}")

        for lf in self.location_fields:
            cols.append(lf)
            if suf and lf.lower().replace(".", "").strip() not in ("pin code", "pincode", "ward no"):
                cols.append(f"{lf}{suf}")

        cols.append("Polling Station Name")
        if suf:
            cols.append(f"Polling Station Name{suf}")
        cols.append("Polling Station Address")
        if suf:
            cols.append(f"Polling Station Address{suf}")

        cols.extend([
            "Special Status of Polling Station",
            "Number of Auxiliary Polling Stations",
            "Voter Serial Number (Starting)",
            "Voter Serial Number (Ending)",
            "Number of Male Voters",
            "Number of Female Voters",
            "Number of Third Gender Voters",
            "Total Number of Voters",
            "Issuing Authority",
        ])
        return cols

    def resolve_eroll_params_path(self) -> Optional[Path]:
        if not self.eroll_params_path:
            return None
        p = Path(self.eroll_params_path)
        if not p.is_absolute():
            p = (PIPELINE_ROOT / p).resolve()
        return p if p.exists() else None


def load_state_config(state_or_path: str, state_abb: Optional[str] = None) -> StateConfig:
    _load_env_file(PIPELINE_ROOT / ".env")
    candidate = Path(state_or_path)
    if not candidate.is_file():
        cfg_dir = PIPELINE_ROOT / "configs"
        for name in (f"{state_or_path}.json", f"{state_or_path.lower()}.json", f"{state_or_path.upper()}.json"):
            p = cfg_dir / name
            if p.is_file():
                candidate = p
                break
        if not candidate.is_file() and cfg_dir.is_dir():
            target_low = f"{state_or_path.lower()}.json"
            for p in cfg_dir.glob("*.json"):
                if p.name.lower() == target_low:
                    candidate = p
                    break
    if not candidate.is_file():
        raise FileNotFoundError(f"State config not found: {state_or_path} (checked {candidate})")

    data = json.loads(candidate.read_text(encoding="utf-8"))
    if state_abb:
        data["state_abb"] = state_abb.strip().upper()
        data["state_name"] = state_abb.strip().upper()
    required = ["state_abb", "s3_image_prefix", "location_fields"]
    missing = [k for k in required if not data.get(k)]
    if missing:
        raise ValueError(f"Config {candidate} missing required keys: {missing}")

    ac_range = data.get("ac_range", [1, 1])
    return StateConfig(
        state_abb=data["state_abb"],
        state_name=data.get("state_name", data["state_abb"]),
        language=data.get("language", "auto"),
        dual_language=bool(data.get("dual_language", False)),
        regional_suffix=data.get("regional_suffix", ""),
        ocr_engine=data.get("ocr_engine", "auto"),
        s3_image_prefix=data["s3_image_prefix"],
        s3_pdf_prefix=data.get("s3_pdf_prefix", ""),
        image_filename_regex=data.get("image_filename_regex", r"A(\d+)P(\d+)\.jpg$"),
        ac_range=(int(ac_range[0]), int(ac_range[1])),
        location_fields=list(data["location_fields"]),
        mandatory_location_fields=list(data.get("mandatory_location_fields", ["District", "PIN Code"])),
        eroll_params_path=data.get("eroll_params_path", ""),
        use_gemini_cleaning=bool(data.get("use_gemini_cleaning", False)),
        gemini_model=data.get("gemini_model", "gemini-2.5-flash-lite"),
        include_sqlite=bool(data.get("include_sqlite", False)),
        max_budget_usd=float(data.get("max_budget_usd") or os.getenv("MAX_BUDGET_USD") or 0.0),
        english_only_acs=[int(x) for x in data.get("english_only_acs", [])],
        devanagari_regional_acs=[int(x) for x in data.get("devanagari_regional_acs", [])],
    )


def get_aws_settings() -> Dict[str, str]:
    _load_env_file(PIPELINE_ROOT / ".env")
    return {
        "aws_access_key_id": os.getenv("AWS_ACCESS_KEY_ID", ""),
        "aws_secret_access_key": os.getenv("AWS_SECRET_ACCESS_KEY", ""),
        "region_name": os.getenv("AWS_REGION", "ap-south-1"),
        "bucket": os.getenv("S3_BUCKET", "voterrolls"),
    }


def get_gemini_api_key() -> str:
    _load_env_file(PIPELINE_ROOT / ".env")
    return os.getenv("GEMINI_API_KEY", "").strip()
