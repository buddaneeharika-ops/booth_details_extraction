import re
from typing import Dict, List, Tuple


def apply_state_qc(rows: List[Dict], cfg) -> Tuple[List[Dict], List[Dict]]:
    """
    Rajasthan-specific post-cleaning validation & lightweight normalization hook
    invoked automatically by core.qa_gate.run_qa_gate().
    """
    flags: List[Dict] = []
    for r in rows:
        ac = str(r.get("Assembly Constituency", ""))
        part = str(r.get("Part Number", ""))
        pin = str(r.get("PIN Code") or "").strip()
        if pin and not re.match(r"^3[0-4]\d{4}$", pin):
            flags.append({
                "ac_no": ac,
                "part_no": part,
                "check": "RJ_OUT_OF_STATE_PIN",
                "detail": f"Unexpected non-Rajasthan PIN Code={pin!r}",
            })
        for col in (
            "District",
            "Tehsil",
            "Main Town or Village",
            "Post Office",
            "Police Station",
            "Panchayat",
            "Polling Station Name",
            "Polling Station Address",
            "Sections/Wards Covered in this Part",
        ):
            val = str(r.get(col) or "")
            if val and re.search(r"[\u0900-\u0DFF\u0A00-\u0A7F]", val):
                flags.append({
                    "ac_no": ac,
                    "part_no": part,
                    "check": "RJ_INDIC_RESIDUAL_IN_EN",
                    "detail": f"{col}={val[:50]!r}",
                })
    return rows, flags
