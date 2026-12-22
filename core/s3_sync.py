import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import boto3

from .config_loader import StateConfig, get_aws_settings

_S3_CLIENT = None


def get_s3_client():
    global _S3_CLIENT
    if _S3_CLIENT is not None:
        return _S3_CLIENT
    aws = get_aws_settings()
    kwargs = {"region_name": aws["region_name"]}
    if aws["aws_access_key_id"] and aws["aws_secret_access_key"]:
        kwargs["aws_access_key_id"] = aws["aws_access_key_id"]
        kwargs["aws_secret_access_key"] = aws["aws_secret_access_key"]
    _S3_CLIENT = boto3.client("s3", **kwargs)
    return _S3_CLIENT


def download_ac_images(cfg: StateConfig, ac_num: int, max_workers: int = 4) -> List[Path]:
    """Download all first-page images for one AC using s3.get_object (avoids 403 HeadObject)."""
    ac_dir = cfg.images_dir / str(ac_num)
    ac_dir.mkdir(parents=True, exist_ok=True)

    aws = get_aws_settings()
    bucket = aws["bucket"]
    s3 = get_s3_client()
    prefix = cfg.s3_image_prefix.format(ac=ac_num)

    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith((".jpg", ".jpeg", ".png")):
                keys.append(obj["Key"])

    def _download_one(key: str) -> Optional[Path]:
        dest = ac_dir / os.path.basename(key)
        if dest.exists() and dest.stat().st_size > 1000:
            return dest
        for attempt in range(3):
            try:
                body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                dest.write_bytes(body)
                return dest
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        downloaded = [p for p in pool.map(_download_one, keys) if p is not None]

    fn_re = re.compile(cfg.image_filename_regex, re.IGNORECASE)

    def _sort_key(path: Path) -> int:
        m = fn_re.search(path.name)
        if m and m.lastindex and m.lastindex >= 2:
            return int(m.group(2))
        m_fallback = re.search(r"P(\d+)\.", path.name, re.IGNORECASE)
        return int(m_fallback.group(1)) if m_fallback else 0

    downloaded.sort(key=_sort_key)
    return downloaded


def fetch_pdf_bytes(cfg: StateConfig, ac_num: int, part_no: int, img_stem: str = "") -> Optional[bytes]:
    """Stream source PDF bytes from S3 for Page-2 overflow fallback."""
    if not cfg.s3_pdf_prefix:
        return None
    aws = get_aws_settings()
    bucket = aws["bucket"]
    s3 = get_s3_client()
    pdf_prefix = cfg.s3_pdf_prefix.format(ac=ac_num)

    candidate_names = []
    if img_stem:
        candidate_names.append(f"{img_stem}.pdf")
    candidate_names.append(f"A{ac_num}P{part_no}.pdf")

    # Match prefix + exact stem first; fallback to listing PDFs matching P{part_no}.pdf
    for name in candidate_names:
        key = f"{pdf_prefix.rstrip('/')}/{name}"
        try:
            return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception:
            pass

    try:
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=pdf_prefix)
        pat = re.compile(rf"P0*{part_no}\.pdf$", re.IGNORECASE)
        for obj in resp.get("Contents", []):
            if pat.search(obj["Key"]):
                return s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
    except Exception:
        pass
    return None


def cleanup_ac_images(cfg: StateConfig, ac_num: int) -> None:
    """Remove local cached images for an AC once extraction + QA pass."""
    ac_dir = cfg.images_dir / str(ac_num)
    if ac_dir.exists():
        shutil.rmtree(ac_dir, ignore_errors=True)
