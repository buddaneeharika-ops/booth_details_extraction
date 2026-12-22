import argparse
import asyncio
import pandas as pd
import asyncpg

from common import (
    clean_code_str,
    clean_int,
    clean_str,
    load_db_config,
    normalize_state_abb,
    parse_date_val,
)

db_config = load_db_config()


def normalize_metadata_df(df: pd.DataFrame, default_state: str = "") -> pd.DataFrame:
    """Standardize column names and types for the booth_metadata sheet."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "female_voters" not in out.columns and "female_voteers" in out.columns:
        out = out.rename(columns={"female_voteers": "female_voters"})
    out["state_abb"] = [
        normalize_state_abb(v, default_state=default_state)
        for v in (out["state_abb"] if "state_abb" in out.columns else [None] * len(out))
    ]
    out["ac_no"] = out["ac_no"].map(clean_int)
    out["booth_no"] = out["booth_no"].map(clean_code_str)
    out["date_of_publication"] = out["date_of_publication"].map(parse_date_val)
    return out


async def process_booth_data(
    booth_metadata_df: pd.DataFrame,
    db_config: dict,
    batch_size: int = 1000,
    default_state: str = "",
    conn: asyncpg.Connection = None,
):
    own_conn = conn is None
    if own_conn:
        conn = await asyncpg.connect(**db_config)

    df = normalize_metadata_df(booth_metadata_df, default_state=default_state)
    inserted_count = 0

    try:
        booth_metadata_records = []
        for idx, row in df.iterrows():
            pub_date = row["date_of_publication"]
            state_abb = row["state_abb"]
            ac_no = row["ac_no"]
            booth_no = row["booth_no"]
            if not state_abb or ac_no is None or not booth_no or pub_date is None:
                raise ValueError(
                    f"Invalid required booth_metadata key at row {idx}: "
                    f"state={state_abb!r}, ac={ac_no!r}, booth={booth_no!r}, pub={pub_date!r}"
                )

            record = (
                state_abb,
                int(ac_no),
                booth_no,
                pub_date,
                clean_str(row.get("booth_address")),
                clean_str(row.get("booth_name")),
                clean_int(row.get("female_voters")),
                clean_int(row.get("male_voters")),
                clean_int(row.get("third_gender_voters")),
                clean_int(row.get("total_voters")),
                clean_str(row.get("main_village")),
            )
            booth_metadata_records.append(record)

            if len(booth_metadata_records) >= batch_size:
                await process_booth_metadata_batch(conn, booth_metadata_records)
                inserted_count += len(booth_metadata_records)
                booth_metadata_records = []

        if booth_metadata_records:
            await process_booth_metadata_batch(conn, booth_metadata_records)
            inserted_count += len(booth_metadata_records)
    finally:
        if own_conn and conn:
            await conn.close()
            print("✅ Connection closed.")

    print(f"✅ Total booth_metadata processed rows: {inserted_count}")
    return inserted_count


async def process_booth_metadata_batch(conn, records):
    try:
        await conn.executemany(
            """
            INSERT INTO public.booth_metadata (
                state_abb, ac_no, booth_no, date_of_publication,
                booth_address, booth_name, female_voters, male_voters,
                third_gender_voters, total_voters, main_village
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            ON CONFLICT (state_abb, ac_no, booth_no, date_of_publication)
            DO UPDATE SET
                booth_address = EXCLUDED.booth_address,
                booth_name = EXCLUDED.booth_name,
                female_voters = EXCLUDED.female_voters,
                male_voters = EXCLUDED.male_voters,
                third_gender_voters = EXCLUDED.third_gender_voters,
                total_voters = EXCLUDED.total_voters,
                main_village = EXCLUDED.main_village
            """,
            records,
        )
        print(f"✅ Inserted/updated batch of {len(records)} booth_metadata records")
    except Exception as e:
        print(f"❌ Error in booth_metadata batch insert: {e}")
        if records:
            print(f"First record in failed batch: {records[0]}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insert booth_metadata sheet into PostgreSQL.")
    parser.add_argument("--file", default=r"C:\Users\Mithilesh Bele\Downloads\DL_Booth_Details_DB.xlsx")
    parser.add_argument("--state", default="")
    args = parser.parse_args()

    async def main():
        df = pd.read_excel(args.file, sheet_name="booth_metadata")
        print(f"📊 booth_metadata rows to insert from {args.file}: {len(df)}")
        await process_booth_data(df, load_db_config(), default_state=args.state)

    asyncio.run(main())
