import os
import re
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import asyncpg
import pandas as pd
from dateutil.parser import parse as dateutil_parse
from dotenv import load_dotenv

STATE_ABB_ALIASES = {
    "CH": "CG",
    "OD": "OR",
}


def load_db_config(env_path: Optional[str] = None) -> dict:
    """Load PostgreSQL credentials from env or fallback to workspace election_uat_DB/.env."""
    load_dotenv(env_path)
    if not os.getenv("DB_HOST"):
        fallback_env = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "election_uat_DB", ".env")
        )
        if os.path.exists(fallback_env):
            load_dotenv(fallback_env)
    return {
        "user": os.getenv("DB_USER"),
        "password": os.getenv("DB_PASSWORD"),
        "database": os.getenv("DB_NAME"),
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT") or 5432),
    }


def normalize_state_abb(raw_state, default_state: str = "") -> str:
    """Normalize state abbreviation and map known aliases (CH->CG, OD->OR) to DB state keys."""
    s = "" if raw_state is None or pd.isna(raw_state) else str(raw_state).strip().upper()
    if s in ("", "NAN", "NONE", "NULL"):
        s = str(default_state or "").strip().upper()
    return STATE_ABB_ALIASES.get(s, s)


def clean_str(val) -> Optional[str]:
    """Convert cell value to trimmed string, or None when empty / NaN / literal 'None'."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return None
    s = str(val).strip()
    if s.lower() in ("", "nan", "none", "null"):
        return None
    return s


def clean_code_str(val) -> Optional[str]:
    """Clean identifier strings (booth_no, pincode, ward_no) by stripping float '.0' suffixes."""
    s = clean_str(val)
    if s is None:
        return None
    return re.sub(r"^(\d+)\.0+$", r"\1", s)


def clean_int(val) -> Optional[int]:
    """Convert numeric cell value cleanly to int, returning None when blank/invalid."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return None
    try:
        s = str(val).strip()
        if s.lower() in ("", "nan", "none", "null"):
            return None
        return int(float(s))
    except (ValueError, TypeError):
        return None


def parse_date_val(val) -> Optional[date]:
    """Parse pandas Timestamp / datetime / date / DD-MM-YYYY string into Python date."""
    if val is None or (not isinstance(val, (str, date, datetime, pd.Timestamp)) and pd.isna(val)):
        return None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.date()
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = clean_str(val)
    if not s:
        return None
    try:
        return pd.to_datetime(s, dayfirst=True).date()
    except Exception:
        try:
            return dateutil_parse(s, dayfirst=True).date()
        except Exception:
            return None


def _attach_pub_dates_from_workbook(
    df: pd.DataFrame, excel_path: Optional[str], default_state: str
) -> pd.DataFrame:
    """Attach (state_abb, date_of_publication) from sheet 'booth_metadata' when available."""
    out = df.copy()
    has_pub = "date_of_publication" in out.columns and out["date_of_publication"].notna().any()
    has_state = "state_abb" in out.columns and out["state_abb"].notna().any()
    if (has_pub and has_state) or not excel_path:
        return out

    try:
        meta_df = pd.read_excel(excel_path, sheet_name="booth_metadata")
        meta_df.columns = [str(c).strip().lower() for c in meta_df.columns]
    except Exception:
        return out

    key_pub: Dict[Tuple[int, str], date] = {}
    key_state: Dict[Tuple[int, str], str] = {}
    for _, r in meta_df.iterrows():
        ac = clean_int(r.get("ac_no"))
        booth = clean_code_str(r.get("booth_no"))
        pub = parse_date_val(r.get("date_of_publication"))
        st = normalize_state_abb(r.get("state_abb"), default_state=default_state)
        if ac is not None and booth and pub is not None:
            key_pub[(ac, booth)] = pub
            if st:
                key_state[(ac, booth)] = st

    if not has_pub and key_pub:
        out["date_of_publication"] = [
            key_pub.get((clean_int(r.get("ac_no")), clean_code_str(r.get("booth_no"))))
            for _, r in out.iterrows()
        ]
    if not has_state and key_state:
        out["state_abb"] = [
            key_state.get((clean_int(r.get("ac_no")), clean_code_str(r.get("booth_no"))), default_state)
            for _, r in out.iterrows()
        ]
    return out


async def get_el_booth_ids(
    df: pd.DataFrame,
    conn: asyncpg.Connection,
    default_state: str = "",
    excel_path: Optional[str] = None,
    lookup_table: str = "booth_metadata",
    batch_size: int = 1000,
) -> pd.DataFrame:
    """
    Resolve el_booth_id from booth_metadata.
    Uses 4-tuple (state_abb, ac_no, booth_no, date_of_publication) whenever publication dates
    are known (or readable from the workbook's booth_metadata sheet) so historical revisions
    in the database are never overwritten by a 2026 push.
    """
    enriched = _attach_pub_dates_from_workbook(df, excel_path, default_state)
    use_pub_date = "date_of_publication" in enriched.columns and enriched["date_of_publication"].notna().all()

    key_to_indices: Dict[tuple, List[int]] = {}
    row_positions = list(enriched.index)

    for pos, idx in enumerate(row_positions):
        row = enriched.loc[idx]
        state_val = normalize_state_abb(row.get("state_abb"), default_state=default_state)
        ac_val = clean_int(row.get("ac_no"))
        booth_val = clean_code_str(row.get("booth_no"))
        if not state_val or ac_val is None or not booth_val:
            continue
        if use_pub_date:
            pub_val = parse_date_val(row.get("date_of_publication"))
            if pub_val is None:
                continue
            key = (state_val, ac_val, booth_val, pub_val)
        else:
            key = (state_val, ac_val, booth_val)
        key_to_indices.setdefault(key, []).append(pos)

    unique_keys = list(key_to_indices.keys())
    print(f"Generated {len(unique_keys)} unique lookup keys (4-key exact date match={use_pub_date}).")
    if not unique_keys:
        enriched["el_booth_id"] = None
        return enriched.dropna(subset=["el_booth_id"])

    el_booth_lookup: Dict[tuple, int] = {}
    if use_pub_date:
        state_dates: Dict[str, set] = {}
        for st, _ac, _b, pub in unique_keys:
            state_dates.setdefault(st, set()).add(pub)
        for st, pubs in state_dates.items():
            sql = f"""
                SELECT state_abb, ac_no, booth_no, date_of_publication, el_booth_id
                FROM {lookup_table}
                WHERE state_abb = $1 AND date_of_publication = ANY($2::date[])
            """
            results = await conn.fetch(sql, st, sorted(pubs))
            for r in results:
                k = (str(r["state_abb"]), int(r["ac_no"]), str(r["booth_no"]), r["date_of_publication"])
                el_booth_lookup[k] = r["el_booth_id"]
    else:
        for i in range(0, len(unique_keys), batch_size):
            batch = unique_keys[i:i + batch_size]
            values = []
            placeholders = []
            for j, key in enumerate(batch):
                o = j * 3
                placeholders.append(f"ROW(${o + 1}, ${o + 2}, ${o + 3})")
                values.extend(key)
            sql = f"""
                SELECT DISTINCT ON (state_abb, ac_no, booth_no)
                    state_abb, ac_no, booth_no, el_booth_id
                FROM {lookup_table}
                WHERE (state_abb, ac_no, booth_no) IN ({", ".join(placeholders)})
                ORDER BY state_abb, ac_no, booth_no, date_of_publication DESC
            """
            results = await conn.fetch(sql, *values)
            for r in results:
                k = (str(r["state_abb"]), int(r["ac_no"]), str(r["booth_no"]))
                el_booth_lookup[k] = r["el_booth_id"]

    el_booth_ids: List[Optional[int]] = [None] * len(row_positions)
    for key, positions in key_to_indices.items():
        if key in el_booth_lookup:
            found_id = el_booth_lookup[key]
            for pos in positions:
                el_booth_ids[pos] = found_id

    enriched["el_booth_id"] = el_booth_ids
    result_df = enriched.dropna(subset=["el_booth_id"]).copy()
    print(f"✅ Found IDs for {len(el_booth_lookup)}/{len(unique_keys)} keys; matched rows: {len(result_df)}/{len(enriched)}")
    return result_df
