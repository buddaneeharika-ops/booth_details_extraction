import argparse
import asyncio
import pandas as pd
import asyncpg

from common import (
    clean_int,
    clean_str,
    get_el_booth_ids as common_get_el_booth_ids,
    load_db_config,
    parse_date_val,
)

DB_CONFIG = load_db_config()
INPUT_FILE_PATH = r"C:\Users\Mithilesh Bele\Downloads\DL_Booth_Details_DB.xlsx"
SHEET_NAME = "booth_metadata_polling_station"
DEFAULT_STATE = "DL"
LOOKUP_TABLE = "booth_metadata"
TARGET_TABLE = "booth_metadata_polling_station"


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


async def insert_booth_polling_station_batch(conn, records):
    if not records:
        return
    try:
        await conn.executemany(
            f"""
            INSERT INTO {TARGET_TABLE} (
                el_booth_id,
                special_status_of_polling_station,
                number_of_auxiliary_polling_stations,
                no_name_of_sections,
                year_of_revision,
                qualifying_date,
                type_of_revision,
                identification_of_electoral_roll,
                voter_serial_number_starting,
                voter_serial_number_ending,
                issuing_authority,
                location_type
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12
            )
            ON CONFLICT (el_booth_id) DO UPDATE SET
                special_status_of_polling_station = EXCLUDED.special_status_of_polling_station,
                number_of_auxiliary_polling_stations = EXCLUDED.number_of_auxiliary_polling_stations,
                no_name_of_sections = EXCLUDED.no_name_of_sections,
                year_of_revision = EXCLUDED.year_of_revision,
                qualifying_date = EXCLUDED.qualifying_date,
                type_of_revision = EXCLUDED.type_of_revision,
                identification_of_electoral_roll = EXCLUDED.identification_of_electoral_roll,
                voter_serial_number_starting = EXCLUDED.voter_serial_number_starting,
                voter_serial_number_ending = EXCLUDED.voter_serial_number_ending,
                issuing_authority = EXCLUDED.issuing_authority,
                location_type = COALESCE(EXCLUDED.location_type, booth_metadata_polling_station.location_type)
            """,
            records,
        )
        print(f"✅ Inserted/updated batch of {len(records)} {TARGET_TABLE} records")
    except Exception as e:
        print(f"❌ Error in {TARGET_TABLE} batch insert: {e}")
        if records:
            print(f"First record in failed batch: {records[0]}")
        raise


async def process_booth_polling_station_data(df: pd.DataFrame, conn, batch_size: int = 1000):
    if "el_booth_id" not in df.columns:
        raise RuntimeError("'el_booth_id' column missing before polling station insert.")

    inserted_count = 0
    records = []

    for _, row in df.iterrows():
        if pd.isna(row["el_booth_id"]):
            raise ValueError("Missing el_booth_id in polling station row.")

        special_status = (
            clean_str(row.get("special_status_of_polling_station"))
            or clean_str(row.get("special_status_of_polling_stations"))
        )
        record = (
            int(float(row["el_booth_id"])),
            special_status,
            clean_int(row.get("number_of_auxiliary_polling_stations")),
            clean_str(row.get("no_name_of_sections")),
            clean_int(row.get("year_of_revision")),
            parse_date_val(row.get("qualifying_date")),
            clean_str(row.get("type_of_revision")),
            clean_str(row.get("identification_of_electoral_roll")),
            clean_int(row.get("voter_serial_number_starting")),
            clean_int(row.get("voter_serial_number_ending")),
            clean_str(row.get("issuing_authority")),
            clean_str(row.get("location_type")),
        )
        records.append(record)

        if len(records) >= batch_size:
            await insert_booth_polling_station_batch(conn, records)
            inserted_count += len(records)
            records = []

    if records:
        await insert_booth_polling_station_batch(conn, records)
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
        return await process_booth_polling_station_data(df_with_ids, conn, batch_size=5000)
    finally:
        if own_conn and conn:
            await conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insert booth_metadata_polling_station sheet into PostgreSQL.")
    parser.add_argument("--file", default=INPUT_FILE_PATH)
    parser.add_argument("--state", default=DEFAULT_STATE)
    args = parser.parse_args()
    asyncio.run(run_for_excel(args.file, default_state=args.state))
