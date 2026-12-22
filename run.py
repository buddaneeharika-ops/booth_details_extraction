import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from core.config_loader import StateConfig, load_state_config
from core.exporter import rebuild_excel_from_csv, write_ac_to_csv
from core.gemini_cleaner import (
    BudgetLimitExceeded,
    BudgetTracker,
    clean_ac_booths_with_gemini,
    finalize_ac_records,
    load_eroll_params,
)
from core.layout_parser import parse_cropped_merged_page
from core.ocr_router import detect_language_from_image
from core.pdf_fallback import recover_from_pdf_page2
from core.qa_gate import append_qa_report, run_qa_gate
from core.s3_sync import cleanup_ac_images, download_ac_images

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def _load_progress(cfg: StateConfig) -> Dict:
    if cfg.progress_path.exists():
        try:
            return json.loads(cfg.progress_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_progress(cfg: StateConfig, ac_num: int, stage: str, booths: int, qa_flags: int) -> None:
    prog = _load_progress(cfg)
    prog[str(ac_num)] = {
        "status": "completed" if stage in ("all", "clean") else "ocr_done",
        "booths": booths,
        "qa_flags": qa_flags,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cfg.progress_path.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def _raw_ocr_ac_path(cfg: StateConfig, ac_num: int) -> Path:
    return cfg.output_dir / "raw_ocr" / f"ac_{ac_num:03d}.jsonl"


def _save_raw_ocr_ac(cfg: StateConfig, ac_num: int, raw_records: List[Dict]) -> None:
    """Persist AC raw OCR records atomically to per-AC JSONL (O(1) & process-safe)."""
    p = _raw_ocr_ac_path(cfg, ac_num)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(p)


def _load_raw_ocr_ac(cfg: StateConfig, ac_num: int) -> List[Dict]:
    p = _raw_ocr_ac_path(cfg, ac_num)
    if p.exists():
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cfg.raw_ocr_path.exists():
        return []
    out = []
    for line in cfg.raw_ocr_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if int(obj.get("ac_no", 0)) == ac_num:
            out.append(obj)
    return out


_WORKER_CFG: Optional[StateConfig] = None


def _init_ocr_worker(state_arg: str) -> None:
    global _WORKER_CFG
    os.environ["INDRA_OCR_THREADS"] = "1"
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS", "ORT_INTER_OP_NUM_THREADS"):
        os.environ[env_k] = "1"
    _WORKER_CFG = load_state_config(state_arg)


def _ocr_single_image(args: Tuple[str, int, str]) -> Optional[Dict]:
    img_str, ac_num, dbg_str = args
    cfg = _WORKER_CFG
    assert cfg is not None
    img_path = Path(img_str)
    gray = cv2.imread(img_str, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    m_fn = re.search(cfg.image_filename_regex, img_path.name, re.I)
    p_hint = int(m_fn.group(2)) if m_fn else 0
    rec = parse_cropped_merged_page(gray, cfg, ac_hint=ac_num, part_hint=p_hint, save_debug_path=(dbg_str or None))
    if rec.get("needs_page2"):
        p2 = recover_from_pdf_page2(
            cfg,
            ac_num=rec["ac_no"] or ac_num,
            part_no=rec["part_no"],
            img_stem=img_path.stem,
            need_ps=(not rec.get("ps_address_raw") or not rec.get("ps_name_raw")),
            need_demog=(rec.get("total_voters", 0) == 0),
        )
        if p2:
            if p2.get("ps_address_raw"):
                rec["ps_name_raw"] = p2.get("ps_name_raw") or rec["ps_name_raw"]
                rec["ps_address_raw"] = p2["ps_address_raw"]
                rec["special_status"] = p2.get("special_status", rec["special_status"])
                rec["auxiliary_booths"] = p2.get("auxiliary_booths", rec["auxiliary_booths"])
            if p2.get("extra_sec_lines"):
                rec["sections_raw"].extend(p2["extra_sec_lines"])
            if "demog" in p2:
                s0, s1, m, fem, tg, tot = p2["demog"]
                rec["serial_start"] = s0
                rec["serial_end"] = s1
                rec["male_voters"] = m
                rec["female_voters"] = fem
                rec["third_gender_voters"] = tg
                rec["total_voters"] = tot
    return rec


def extract_ac_raw(
    cfg: StateConfig,
    ac_num: int,
    prefetched_files=None,
    save_debug_merged: bool = False,
    ocr_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[Dict]:
    t0 = time.time()
    img_files = prefetched_files if prefetched_files is not None else download_ac_images(cfg, ac_num)
    if not img_files:
        print(f"  [AC {ac_num}] No images found.")
        return []

    if cfg.language == "auto":
        first_gray = cv2.imread(str(img_files[0]), cv2.IMREAD_GRAYSCALE)
        if first_gray is not None:
            detected = detect_language_from_image(first_gray)
            cfg.language = detected
            print(f"  [AC {ac_num}] Auto-detected language: {cfg.language}")

    debug_dir = (cfg.output_dir / "debug_merged" / str(ac_num)) if save_debug_merged else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    raw_records: List[Dict] = []
    if executor is not None and ocr_workers > 1:
        tasks = [
            (str(img_path), ac_num, str(debug_dir / f"{img_path.stem}_merged.jpg") if (debug_dir and idx <= 3) else "")
            for idx, img_path in enumerate(img_files, 1)
        ]
        for idx, rec in enumerate(executor.map(_ocr_single_image, tasks, chunksize=8), 1):
            if rec is not None:
                raw_records.append(rec)
            if idx % 100 == 0 or idx == len(tasks):
                print(f"  [AC {ac_num}] OCR {idx}/{len(tasks)} ({time.time() - t0:.1f}s)")
        return raw_records

    for idx, img_path in enumerate(img_files, 1):
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        m_fn = re.search(cfg.image_filename_regex, img_path.name, re.I)
        p_hint = int(m_fn.group(2)) if m_fn else 0
        dbg = str(debug_dir / f"{img_path.stem}_merged.jpg") if (debug_dir and idx <= 3) else None
        rec = parse_cropped_merged_page(gray, cfg, ac_hint=ac_num, part_hint=p_hint, save_debug_path=dbg)

        if rec.get("needs_page2"):
            p2 = recover_from_pdf_page2(
                cfg,
                ac_num=rec["ac_no"] or ac_num,
                part_no=rec["part_no"],
                img_stem=img_path.stem,
                need_ps=(not rec.get("ps_address_raw") or not rec.get("ps_name_raw")),
                need_demog=(rec.get("total_voters", 0) == 0),
            )
            if p2:
                if p2.get("ps_address_raw"):
                    rec["ps_name_raw"] = p2.get("ps_name_raw") or rec["ps_name_raw"]
                    rec["ps_address_raw"] = p2["ps_address_raw"]
                    rec["special_status"] = p2.get("special_status", rec["special_status"])
                    rec["auxiliary_booths"] = p2.get("auxiliary_booths", rec["auxiliary_booths"])
                if p2.get("extra_sec_lines"):
                    rec["sections_raw"].extend(p2["extra_sec_lines"])
                if "demog" in p2:
                    s0, s1, m, fem, tg, tot = p2["demog"]
                    rec["serial_start"] = s0
                    rec["serial_end"] = s1
                    rec["male_voters"] = m
                    rec["female_voters"] = fem
                    rec["third_gender_voters"] = tg
                    rec["total_voters"] = tot

        raw_records.append(rec)
        if idx % 50 == 0 or idx == len(img_files):
            print(f"  [AC {ac_num}] OCR {idx}/{len(img_files)} ({time.time() - t0:.1f}s)")

    return raw_records


def _backfill_ac_headers(raw_records: List[Dict]) -> None:
    """Propagate majority AC/PC header fields within an AC to rows where header OCR dropped them."""
    from collections import Counter
    pc_counts = Counter(
        (int(r.get("pc_no") or 0), (r.get("pc_name") or "").strip())
        for r in raw_records
        if int(r.get("pc_no") or 0) > 0 and (r.get("pc_name") or "").strip()
    )
    ac_counts = Counter((r.get("ac_name") or "").strip() for r in raw_records if (r.get("ac_name") or "").strip())
    mode_pc = pc_counts.most_common(1)[0][0] if pc_counts else (0, "")
    mode_ac = ac_counts.most_common(1)[0][0] if ac_counts else ""
    for r in raw_records:
        if int(r.get("pc_no") or 0) <= 0 and mode_pc[0] > 0:
            r["pc_no"] = mode_pc[0]
        if not (r.get("pc_name") or "").strip() and mode_pc[1]:
            r["pc_name"] = mode_pc[1]
        if not (r.get("ac_name") or "").strip() and mode_ac:
            r["ac_name"] = mode_ac


def process_ac(
    cfg: StateConfig,
    ac_num: int,
    stage: str = "all",
    prefetched_files=None,
    save_debug_merged: bool = False,
    cleanup_images: bool = False,
    update_excel: bool = True,
    budget_tracker: BudgetTracker = None,
    ocr_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> None:
    print(f"\n=== [{cfg.state_abb}] AC {ac_num} (stage={stage}) ===")
    eroll_params = load_eroll_params(cfg, ac_num)

    if stage in ("all", "ocr"):
        raw_records = extract_ac_raw(
            cfg, ac_num,
            prefetched_files=prefetched_files,
            save_debug_merged=save_debug_merged,
            ocr_workers=ocr_workers,
            executor=executor,
        )
        if not raw_records:
            return
        _save_raw_ocr_ac(cfg, ac_num, raw_records)
        if stage == "ocr":
            _save_progress(cfg, ac_num, "ocr", len(raw_records), 0)
            if cleanup_images:
                cleanup_ac_images(cfg, ac_num)
            return
    else:
        raw_records = _load_raw_ocr_ac(cfg, ac_num)
        if not raw_records:
            print(f"  [AC {ac_num}] No raw OCR found in {cfg.raw_ocr_path}. Run --stage ocr first.")
            return

    _backfill_ac_headers(raw_records)
    cleaned_records = clean_ac_booths_with_gemini(raw_records, cfg, ac_num, eroll_params, budget_tracker=budget_tracker)
    final_rows = finalize_ac_records(cleaned_records, cfg, eroll_params, budget_tracker=budget_tracker)

    qa = run_qa_gate(final_rows, cfg)
    append_qa_report(qa["flags"], cfg.qa_report_path, ac_num)
    print(f"  [AC {ac_num}] QA Gate: checked={qa['rows_checked']}, flags={qa['flag_count']}")

    write_ac_to_csv(final_rows, cfg, ac_num)
    if update_excel:
        total_rows = rebuild_excel_from_csv(cfg)
        print(f"  [AC {ac_num}] Excel rebuilt ({total_rows} total rows) -> {cfg.xlsx_path.name}")

    _save_progress(cfg, ac_num, stage, len(final_rows), qa["flag_count"])
    if cleanup_images and qa["passed"]:
        cleanup_ac_images(cfg, ac_num)


def main():
    parser = argparse.ArgumentParser(description="Unified Config-Driven Booth Details Extraction Pipeline")
    parser.add_argument("--state", required=True, help="State abbreviation (e.g. TN, MP, LD) or path to JSON config")
    parser.add_argument("--ac", nargs="+", type=int, help="Single AC (--ac 1) or inclusive range (--ac 1 10)")
    parser.add_argument("--stage", choices=["all", "ocr", "clean"], default="all", help="Pipeline stage(s) to execute")
    parser.add_argument("--force", action="store_true", help="Reprocess already completed ACs")
    parser.add_argument("--offline", action="store_true", help="Force $0 offline mode (disable Gemini text cleaning)")
    parser.add_argument("--cleanup-images", action="store_true", help="Delete AC local image cache after QA passes")
    parser.add_argument("--save-debug-merged", action="store_true", help="Save sample cropped & merged images")
    parser.add_argument("--excel-every", type=int, default=10, help="Rebuild 3-sheet Excel DB every N ACs")
    parser.add_argument("--max-budget-usd", type=float, default=None, help="Override strict Gemini API spend cap in USD")
    parser.add_argument("--ocr-workers", type=int, default=1, help="Parallel OCR worker processes for stage ocr/all (e.g. 6)")
    args = parser.parse_args()

    cfg = load_state_config(args.state)
    if args.offline:
        cfg.use_gemini_cleaning = False
    if args.max_budget_usd is not None:
        cfg.max_budget_usd = args.max_budget_usd

    budget_tracker = None
    if cfg.use_gemini_cleaning and args.stage in ("all", "clean") and cfg.max_budget_usd > 0:
        usage_csv = cfg.output_dir / f"{cfg.state_abb.lower()}_api_token_usage.csv"
        budget_tracker = BudgetTracker(usage_csv, cfg.max_budget_usd)
        print(f"Budget Guard: Spent ${budget_tracker.total_cost_usd:.5f} / Cap ${budget_tracker.max_budget:.2f} USD")

    if args.ac and len(args.ac) == 1:
        ac_start, ac_end = args.ac[0], args.ac[0]
    elif args.ac and len(args.ac) >= 2:
        ac_start, ac_end = args.ac[0], args.ac[1]
    else:
        ac_start, ac_end = cfg.ac_range

    prog = _load_progress(cfg)
    target_acs = [
        a for a in range(ac_start, ac_end + 1)
        if args.force
        or (args.stage == "ocr" and prog.get(str(a), {}).get("status") not in ("ocr_done", "completed"))
        or (args.stage in ("all", "clean") and prog.get(str(a), {}).get("status") != "completed")
    ]

    print(f"State: {cfg.state_name} ({cfg.state_abb}) | Lang={cfg.language} | OCR={cfg.ocr_engine} | Targets={len(target_acs)} ACs")
    if not target_acs:
        print("All target ACs already completed.")
        return

    ocr_executor: Optional[ProcessPoolExecutor] = None
    if args.stage in ("all", "ocr") and args.ocr_workers > 1:
        ocr_executor = ProcessPoolExecutor(max_workers=args.ocr_workers, initializer=_init_ocr_worker, initargs=(args.state,))

    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_future = None
            for idx, ac in enumerate(target_acs):
                prefetched = next_future.result() if next_future is not None else None
                if args.stage in ("all", "ocr") and idx + 1 < len(target_acs):
                    next_future = prefetch_pool.submit(download_ac_images, cfg, target_acs[idx + 1])
                else:
                    next_future = None

                do_excel = ((idx + 1) % args.excel_every == 0) or (idx == len(target_acs) - 1)
                try:
                    process_ac(
                        cfg,
                        ac,
                        stage=args.stage,
                        prefetched_files=prefetched,
                        save_debug_merged=args.save_debug_merged,
                        cleanup_images=args.cleanup_images,
                        update_excel=do_excel,
                        budget_tracker=budget_tracker,
                        ocr_workers=args.ocr_workers,
                        executor=ocr_executor,
                    )
                except BudgetLimitExceeded as exc:
                    print("\n" + "!" * 72)
                    print(f"BUDGET LIMIT REACHED — HALTING BEFORE EXCEEDING LIMIT: {exc}")
                    print(f"Progress & raw OCR checkpointed up to AC {ac}. Rebuilding partial Excel before exit.")
                    print("!" * 72)
                    if cfg.csv_path.exists():
                        rebuild_excel_from_csv(cfg)
                    sys.exit(2)
    finally:
        if ocr_executor is not None:
            ocr_executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
