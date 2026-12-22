from typing import Dict, List, Tuple

from core.config_loader import StateConfig


def apply_state_qc(rows: List[Dict], cfg: StateConfig) -> Tuple[List[Dict], List[Dict]]:
    """
    Hook for state-specific post-extraction QC rules and custom flags.
    Create qc/<state_abb_lowercase>_qc.py defining apply_state_qc(rows, cfg)
    returning (updated_rows, custom_qa_flags).
    """
    return rows, []
