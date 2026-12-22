import csv
import os
from pathlib import Path
from typing import Dict, List

import openpyxl

from .config_loader import StateConfig


def _pick_loc(row: Dict, candidates: List[str]) -> str:
    for c in candidates:
        if c in row:
            return str(row.get(c, ""))
    return ""


def write_ac_to_csv(records: List[Dict], cfg: StateConfig, ac_num: int) -> None:
    """Safely insert or replace an AC's rows in the state's Master CSV."""
    cols = cfg.csv_columns
    if cfg.csv_path.exists():
        kept: List[Dict] = []
        has_ac = False
        with cfg.csv_path.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if str(r.get("Assembly Constituency", "")) == str(ac_num):
                    has_ac = True
                else:
                    kept.append(r)

        if has_ac:
            tmp = cfg.csv_path.with_suffix(".csv.tmp")
            with tmp.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(kept)
                writer.writerows(records)
            os.replace(tmp, cfg.csv_path)
            return

        with cfg.csv_path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writerows(records)
    else:
        tmp = cfg.csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        os.replace(tmp, cfg.csv_path)


def rebuild_excel_from_csv(cfg: StateConfig) -> int:
    """
    Build the standard 3-sheet Database Excel Workbook using openpyxl write_only=True
    and atomic os.replace (no SQLite .db created).
    """
    if not cfg.csv_path.exists():
        return 0

    tmp_xlsx = Path(str(cfg.xlsx_path) + ".tmp.xlsx")
    wb = openpyxl.Workbook(write_only=True)

    ws1 = wb.create_sheet(title="booth_metadata_admin")
    ws1.append([
        "state_abb", "ac_no", "booth_no", "ac_name", "pc_no_name",
        "district", "ward_no", "post_office", "police_station",
        "panchayat", "block", "taluka", "tehsil", "sub_division", "pincode",
    ])

    ws2 = wb.create_sheet(title="booth_metadata")
    ws2.append([
        "state_abb", "ac_no", "booth_no", "date_of_publication",
        "booth_name", "booth_address", "main_village",
        "male_voters", "female_voters", "third_gender_voters", "total_voters",
    ])

    ws3 = wb.create_sheet(title="booth_metadata_polling_station")
    ws3.append([
        "ac_no", "booth_no", "year_of_revision", "qualifying_date",
        "type_of_revision", "identification_of_electoral_roll",
        "special_status_of_polling_stations",
        "number_of_auxiliary_polling_stations", "no_name_of_sections",
        "voter_serial_number_starting", "voter_serial_number_ending",
        "issuing_authority",
    ])

    row_cnt = 0
    with cfg.csv_path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            row_cnt += 1
            ac_no = int(r["Assembly Constituency"] or 0)
            part_no = int(r["Part Number"] or 0)
            pc_str = f"{r.get('Parliamentary Constituency', '')} - {r.get('Parliamentary Constituency Name', '')}".strip(" -")

            main_village = _pick_loc(r, ["Main Town or Village", "Main City/Village", "Main Village"])
            ward_no = _pick_loc(r, ["Ward No.", "Ward No", "Ward"])
            sub_division = _pick_loc(r, ["Subdivision", "Subdivision/Tehsil"])
            taluka = _pick_loc(r, ["Taluka", "Taluk"])
            tehsil = _pick_loc(r, ["Tehsil/Mandal", "Tehsil"])

            ws1.append([
                cfg.state_abb, ac_no, part_no, r.get("Assembly Constituency Name", ""), pc_str,
                r.get("District", ""), ward_no, r.get("Post Office", ""), r.get("Police Station", ""),
                r.get("Panchayat", ""), r.get("Block", ""), taluka, tehsil, sub_division, r.get("PIN Code", ""),
            ])

            ws2.append([
                cfg.state_abb, ac_no, part_no, r.get("Date of Publication", ""),
                r.get("Polling Station Name", ""), r.get("Polling Station Address", ""), main_village,
                int(r.get("Number of Male Voters") or 0),
                int(r.get("Number of Female Voters") or 0),
                int(r.get("Number of Third Gender Voters") or 0),
                int(r.get("Total Number of Voters") or 0),
            ])

            ws3.append([
                ac_no, part_no, int(r.get("Year of Revision") or 2026),
                r.get("Qualifying Date", ""), r.get("Type of Revision", ""),
                r.get("Identification of Electoral Roll", ""),
                r.get("Special Status of Polling Station", ""),
                int(r.get("Number of Auxiliary Polling Stations") or 0),
                r.get("Sections/Wards Covered in this Part", ""),
                int(r.get("Voter Serial Number (Starting)") or 1),
                int(r.get("Voter Serial Number (Ending)") or 0),
                r.get("Issuing Authority", ""),
            ])

    wb.save(tmp_xlsx)
    wb.close()
    os.replace(tmp_xlsx, cfg.xlsx_path)
    return row_cnt
