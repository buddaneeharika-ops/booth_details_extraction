import re
from typing import Dict

import cv2
import numpy as np
import pymupdf

from .config_loader import StateConfig
from .layout_parser import (
    DEMOG_HDR_RE,
    EL_HDR_RE,
    PS_ADDR_LBL_RE,
    PS_HDR_RE,
    PS_NAME_LBL_RE,
    SIG_FOOTER_RE,
    extract_demog_from_boxes,
    extract_ps_from_lines,
    normalize_digits,
)
from .ocr_router import run_ocr
from .s3_sync import fetch_pdf_bytes


def recover_from_pdf_page2(
    cfg: StateConfig,
    ac_num: int,
    part_no: int,
    img_stem: str,
    need_ps: bool,
    need_demog: bool,
) -> Dict:
    """
    Stream source PDF from S3 via PyMuPDF, render Page 2 at 300 DPI,
    and extract overflowed Polling Station details, extra Sections, or Elector counts.
    """
    pdf_bytes = fetch_pdf_bytes(cfg, ac_num, part_no, img_stem=img_stem)
    if not pdf_bytes:
        return {}

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(doc) < 2:
            return {}
        pix = doc[1].get_pixmap(dpi=300)
    finally:
        doc.close()

    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if pix.n >= 3 else arr
    h, w = gray.shape[:2]

    crop = gray if need_ps else gray[:int(0.55 * h), :]
    lines = run_ocr(crop, language=cfg.language, engine_override=cfg.ocr_engine)
    out: Dict = {}

    footer_lines = [
        l for l in lines
        if l["cy"] > 0.96 * h and ("Total Pages" in l["text"] or "Date of Publication" in l["text"])
    ]
    footer_y = min(l["cy"] for l in footer_lines) - 20 if footer_lines else (0.975 * h if need_ps else 0.54 * h)

    if need_ps:
        ps_headers = [l for l in lines if PS_HDR_RE.search(normalize_digits(l["text"]))]
        ps_header_y = ps_headers[0]["cy"] if ps_headers else None
        if ps_header_y is None:
            ps_sub = [l for l in lines if PS_NAME_LBL_RE.search(l["text"])]
            if ps_sub:
                ps_header_y = ps_sub[0]["cy"] - 0.03 * h

        el_headers = [l for l in lines if EL_HDR_RE.search(normalize_digits(l["text"]))]
        el_header_y = el_headers[0]["cy"] if el_headers else footer_y

        if ps_header_y is not None:
            ps_lines = [l for l in lines if ps_header_y <= l["cy"] < el_header_y]
            ps_name, ps_address, special_status, aux_booths = extract_ps_from_lines(ps_lines, w, part_no)
            if ps_name:
                out["ps_name_raw"] = ps_name
            if ps_address and not re.search(r"Nazri\s*Naksha|Cad\s*View|Front\s*View", ps_address, re.I):
                out["ps_address_raw"] = ps_address
            out["special_status"] = special_status
            out["auxiliary_booths"] = aux_booths
            if ps_header_y > 120:
                out["extra_sec_lines"] = [l["text"] for l in lines if 95 < l["cy"] < ps_header_y and l["cx"] < 0.42 * w]
        elif el_header_y > 100:
            left_p2 = [l for l in lines if 80 < l["cy"] < el_header_y - 10 and l["cx"] < 0.55 * w]
            addr_lbls = [l for l in left_p2 if PS_ADDR_LBL_RE.search(l["text"])]
            if addr_lbls:
                ay = addr_lbls[0]["cy"]
                addr_parts = [l["text"] for l in left_p2 if l["cy"] > ay + 10]
            elif el_headers:
                addr_parts = [l["text"] for l in left_p2]
            else:
                addr_parts = []
            p2_addr = re.sub(r",\s*,", ",", " ".join(addr_parts).strip())
            if p2_addr and not re.search(r"Nazri\s*Naksha|Cad\s*View|Front\s*View", p2_addr, re.I):
                out["ps_address_raw"] = p2_addr

    if need_demog:
        sig_lines = [l for l in lines if SIG_FOOTER_RE.search(l["text"])]
        sig_y = min(l["cy"] for l in sig_lines) - 20 if sig_lines else footer_y

        col_hdrs = [l for l in lines if DEMOG_HDR_RE.search(l["text"]) and 90 < l["cy"] < sig_y]
        min_y = (max(l["cy"] for l in col_hdrs) + 25) if col_hdrs else 95

        el_lines = [l for l in lines if min_y <= l["cy"] < sig_y]
        num_boxes = [l for l in el_lines if re.fullmatch(r"\d+", normalize_digits(l["text"]))]
        hdr_context = [l for l in lines if 90 < l["cy"] < sig_y]
        if num_boxes:
            out["demog"] = extract_demog_from_boxes(num_boxes, el_lines=hdr_context)

    return out
