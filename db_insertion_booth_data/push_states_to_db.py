import argparse
import asyncio
import os
import time
from typing import Dict, List, Tuple

import asyncpg
import pandas as pd

import booth_details
import booth_metadata_admin
import booth_metadata_polling_station
from common import clean_code_str, clean_int, load_db_config

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

POST_SIR_2026_WORKBOOKS: List[Tuple[str, str]] = [
    ("LD", r"LD\LD_Booth_Details_DB.xlsx"),
    ("AN", r"AN\AN_Booth_Details_DB.xlsx"),
    ("CG", r"CH\CG_Booth_Details_DB.xlsx"),
    ("PY", r"PY\PY_Booth_Details_DB.xlsx"),
    ("GA", r"GA\GA_Booth_Details_DB.xlsx"),
    ("UK", r"UK\UK_Booth_Details_DB.xlsx"),
    ("PB", r"PB\PB_Booth_Details_DB.xlsx"),
    ("CT", r"CT\CT_Booth_Details_DB.xlsx"),
    ("KL", r"KL\KL_Booth_Details_DB.xlsx"),
    ("OR", r"OD\OR_Booth_Details_DB.xlsx"),
    ("KA", r"KA\KA_Booth_Details_DB.xlsx"),
    ("MP", r"MP\MP_Booth_Details_DB.xlsx"),
    ("TN", r"TN\TN_Booth_Details_DB.xlsx"),
    ("WB", r"pipeline\output\WB\WB_Booth_Details_DB.xlsx"),
]


def _attach_meta_keys(target_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    out = target_df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    key_map = {}
    for _, r in meta_df.iterrows():
        ac = r["ac_no"]
        booth = r["booth_no"]
        if ac is not None and booth:
            key_map[(int(ac), booth)] = (r["state_abb"], r["date_of_publication"])

    states, pubs = [], []
    for _, r in out.iterrows():
        ac = clean_int(r.get("ac_no"))
        booth = clean_code_str(r.get("booth_no"))
        st, pub = key_map.get((ac, booth), (None, None))
        states.append(st)
        pubs.append(pub)
    out["state_abb"] = states
    out["date_of_publication"] = pubs
    return out


async def push_single_state(conn: asyncpg.Connection, db_cfg: dict, state_abb: str, xlsx_path: str):
    t0 = time.time()
    print(f"\n================ PUSHING {state_abb} ({os.path.basename(xlsx_path)}) ================")
    xl = pd.ExcelFile(xlsx_path)
    meta_raw = pd.read_excel(xl, sheet_name="booth_metadata")
    admin_raw = pd.read_excel(xl, sheet_name="booth_metadata_admin")
    ps_raw = pd.read_excel(xl, sheet_name="booth_metadata_polling_station")

    meta_df = booth_details.normalize_metadata_df(meta_raw, default_state=state_abb)
    admin_df = _attach_meta_keys(admin_raw, meta_df)
    ps_df = _attach_meta_keys(ps_raw, meta_df)

    expected = len(meta_df)
    if len(admin_df) != expected or len(ps_df) != expected:
        raise RuntimeError(
            f"{state_abb} sheet row mismatch: meta={expected}, admin={len(admin_df)}, ps={len(ps_df)}"
        )

    async with conn.transaction():
        c_meta = await booth_details.process_booth_data(
            meta_df, db_cfg, batch_size=2000, default_state=state_abb, conn=conn
        )
        c_admin = await booth_metadata_admin.run_for_excel(
            xlsx_path, default_state=state_abb, conn=conn, df=admin_df
        )
        c_ps = await booth_metadata_polling_station.run_for_excel(
            xlsx_path, default_state=state_abb, conn=conn, df=ps_df
        )

        pub_dates = sorted({d for d in meta_df["date_of_publication"].dropna()})
        verify = await conn.fetchrow(
            """
            SELECT COUNT(*) AS meta_cnt,
                   COUNT(a.el_booth_id) AS admin_cnt,
                   COUNT(p.el_booth_id) AS ps_cnt
            FROM booth_metadata m
            LEFT JOIN booth_metadata_admin a ON m.el_booth_id = a.el_booth_id
            LEFT JOIN booth_metadata_polling_station p ON m.el_booth_id = p.el_booth_id
            WHERE m.state_abb = $1 AND m.date_of_publication = ANY($2::date[])
            """,
            state_abb,
            pub_dates,
        )
        elapsed = time.time() - t0
        print(
            f"✅ VERIFIED {state_abb} in {elapsed:.1f}s: "
            f"inserted=({c_meta}, {c_admin}, {c_ps}) | DB=({verify['meta_cnt']}, {verify['admin_cnt']}, {verify['ps_cnt']})"
        )
        if not (verify["meta_cnt"] == verify["admin_cnt"] == verify["ps_cnt"] == expected):
            raise RuntimeError(f"DB verification mismatch for {state_abb}: expected {expected}, got {dict(verify)}")


async def main(selected_states: List[str], xlsx_override: str = ""):
    db_cfg = load_db_config()
    if xlsx_override:
        if len(selected_states) != 1:
            raise ValueError("--xlsx requires exactly one state code via --states <ST>")
        targets = [(selected_states[0], os.path.abspath(xlsx_override))]
    else:
        targets = []
        for st in selected_states:
            p = os.path.join(BASE_DIR, "output", st, f"{st}_Booth_Details_DB.xlsx")
            if not os.path.exists(p):
                p = os.path.join(BASE_DIR, st, f"{st}_Booth_Details_DB.xlsx")
            targets.append((st, p))
    for st, path in targets:
        conn = await asyncpg.connect(**db_cfg)
        try:
            await push_single_state(conn, db_cfg, st, path)
        finally:
            await conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push Booth Details Excel workbooks to PostgreSQL.")
    parser.add_argument(
        "--states",
        nargs="+",
        required=True,
        help="State codes (e.g. RJ WB KL MP)",
    )
    parser.add_argument(
        "--xlsx",
        default="",
        help="Optional explicit path to *_Booth_Details_DB.xlsx (for a single state)",
    )
    args = parser.parse_args()
    asyncio.run(main([s.upper() for s in args.states], xlsx_override=args.xlsx))
