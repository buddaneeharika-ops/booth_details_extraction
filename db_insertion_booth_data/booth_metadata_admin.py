import argparse
import asyncio
import pandas as pd
import asyncpg

from common import (
    clean_code_str,
    clean_str,
    get_el_booth_ids as common_get_el_booth_ids,
    load_db_config,
)

DB_CONFIG = load_db_config()
INPUT_FILE_PATH = r"C:\Users\Mithilesh Bele\Downloads\DL_Booth_Details_DB.xlsx"
SHEET_NAME = "booth_metadata_admin"
DEFAULT_STATE = "DL"
LOOKUP_TABLE = "booth_metadata"
TARGET_TABLE = "booth_metadata_admin"


async def check_db_schema(conn):
    print(f"🕵️ CHECKING SCHEMA FOR TABLE: {TARGET_TABLE} ...")
    rows = await conn.fetch(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = $1",
        TARGET_TABLE,
    )
    if not rows:
        print(f"⚠️ WARNING: Table '{TARGET_TABLE}' not found in database!")
    else:
        print(f"✅ Found {len(rows)} columns in {TARGET_TABLE}")


async def get_el_booth_ids(
    df: pd.DataFrame,
    conn,
    batch_size: int = 1000,
    default_state: str = DEFAULT_STATE,
    excel_path: str = None,
) -> pd.DataFrame:
    return await common_get_el_booth_ids(
        df=df,
        conn=conn,
        default_state=default_state,
        excel_path=excel_path,
        lookup_table=LOOKUP_TABLE,
        batch_size=batch_size,
    )


async def insert_booth_admin_batch(conn, records):
    if not records:
        return
    try:
        await conn.executemany(
            f"""
            INSERT INTO {TARGET_TABLE} (
                el_booth_id, ac_name, pc_no_name, district, taluka, tehsil,
                sub_division, anchal, anumandal, prakhand, block,
                municipal_body_block, panchayat, post_office, police_station,
                ward_no, booth_latitude, booth_longitude, pincode
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, $16, $17, $18, $19
            )
            ON CONFLICT (el_booth_id) DO UPDATE SET
                ac_name = EXCLUDED.ac_name,
                pc_no_name = EXCLUDED.pc_no_name,
                district = EXCLUDED.district,
                taluka = EXCLUDED.taluka,
                tehsil = EXCLUDED.tehsil,
                sub_division = EXCLUDED.sub_division,
                anchal = EXCLUDED.anchal,
                anumandal = EXCLUDED.anumandal,
                prakhand = EXCLUDED.prakhand,
                block = EXCLUDED.block,
                municipal_body_block = EXCLUDED.municipal_body_block,
                panchayat = EXCLUDED.panchayat,
                post_office = EXCLUDED.post_office,
                police_station = EXCLUDED.police_station,
                ward_no = EXCLUDED.ward_no,
                booth_latitude = COALESCE(EXCLUDED.booth_latitude, booth_metadata_admin.booth_latitude),
                booth_longitude = COALESCE(EXCLUDED.booth_longitude, booth_metadata_admin.booth_longitude),
                pincode = EXCLUDED.pincode
            """,
            records,
        )
        print(f"✅ Inserted/updated batch of {len(records)} {TARGET_TABLE} records")
    except Exception as e:
        print(f"❌ Error in {TARGET_TABLE} batch insert: {e}")
        if records:
            print(f"First record in failed batch: {records[0]}")
        raise


async def process_booth_admin_data(df: pd.DataFrame, conn, batch_size: int = 1000):
    inserted_count = 0
    records = []

    for _, row in df.iterrows():
        sub_div = clean_str(row.get("sub_division")) or clean_str(row.get("subdivision"))
        tehsil = clean_str(row.get("tehsil")) or clean_str(row.get("tehsil_mandal"))
        record = (
            int(row["el_booth_id"]),
            clean_str(row.get("ac_name")),
            clean_str(row.get("pc_no_name")),
            clean_str(row.get("district")),
            clean_str(row.get("taluka")),
            tehsil,
            sub_div,
            clean_str(row.get("anchal")),
            clean_str(row.get("anumandal")),
            clean_str(row.get("prakhand")),
            clean_str(row.get("block")),
            clean_str(row.get("municipal_body_block")),
            clean_str(row.get("panchayat")),
            clean_str(row.get("post_office")),
            clean_str(row.get("police_station")),
            clean_code_str(row.get("ward_no")),
            None,
            None,
            clean_code_str(row.get("pincode")),
        )
        records.append(record)

        if len(records) >= batch_size:
            await insert_booth_admin_batch(conn, records)
            inserted_count += len(records)
            records = []

    if records:
        await insert_booth_admin_batch(conn, records)
        inserted_count += len(records)

    print(f"🏁 Total {TARGET_TABLE} processed rows: {inserted_count}")
    return inserted_count


async def run_for_excel(file_path: str, default_state: str = DEFAULT_STATE, conn=None, df: pd.DataFrame = None):
    if df is None:
        print(f"📂 Reading {SHEET_NAME} from: {file_path}")
        df = pd.read_excel(file_path, sheet_name=SHEET_NAME)
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    own_conn = conn is None
    if own_conn:
        conn = await asyncpg.connect(**load_db_config())
    try:
        df_with_ids = await get_el_booth_ids(df, conn, default_state=default_state, excel_path=file_path)
        if len(df_with_ids) != len(df):
            raise RuntimeError(f"Matched {len(df_with_ids)}/{len(df)} el_booth_ids in {file_path} ({SHEET_NAME})")
        return await process_booth_admin_data(df_with_ids, conn, batch_size=5000)
    finally:
        if own_conn and conn:
            await conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insert booth_metadata_admin sheet into PostgreSQL.")
    parser.add_argument("--file", default=INPUT_FILE_PATH)
    parser.add_argument("--state", default=DEFAULT_STATE)
    args = parser.parse_args()
    asyncio.run(run_for_excel(args.file, default_state=args.state))
