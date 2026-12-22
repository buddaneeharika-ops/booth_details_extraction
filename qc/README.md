# State-Specific QC Extensions

Every state passes through the shared 8-point QA Gate in `core/qa_gate.py` automatically after every AC.

Because each Indian state has minor administrative quirks (for example, state-specific abbreviation conventions or local district validations), you can plug in custom QC logic **without editing `core/`**:

1. Create `qc/<state_abb_lowercase>_qc.py` (e.g., `qc/mp_qc.py` or `qc/tn_qc.py`).
2. Define:
   ```python
   def apply_state_qc(rows, cfg):
       flags = []
       # Inspect/repair rows based on your state observations
       return rows, flags
   ```
3. `core/qa_gate.py` automatically discovers and runs it before writing final CSV/Excel deliverables.
