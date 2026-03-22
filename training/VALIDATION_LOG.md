# Validation Log — MoE Training Scripts

Started: 2026-03-21 20:38 CET  
Completed: 2026-03-21 20:42 CET  
Validator: Oracle 🔮 (subagent)

---

## Summary

**PASS with minor issues** — all 4 files are syntactically valid, structurally sound, and implement the training pipeline correctly. No blocking bugs. Two medium-severity display bugs in loss logging, one design discrepancy in LoRA targets, and several minor issues.

| File | Status | Critical | Medium | Minor |
|---|---|---|---|---|
| train_stage1.py | ✅ COMPLETE | 0 | 1 | 3 |
| train_stage2.py | ✅ COMPLETE | 0 | 2 | 2 |
| evaluate.py | ✅ COMPLETE | 0 | 0 | 2 |
| utils.py | ✅ COMPLETE | 0 | 0 | 3 |

---

## File 1: train_stage1.py

**Status: COMPLETE**

### Checks

- [x] Syntax valid (AST parse)
- [x] Imports resolvable — all 22 top-level utils imports exist in utils.py; `load_checkpoint` lazy-imported at L238 (also exists in utils.py)
- [x] No undefined variables
- [x] CLI args match README-practical.md — all 10 checked params match perfectly ✓
- [x] Memory calculations correct — docstring VRAM budget (~8.6 GB) matches README §3
- [x] ROCm-specific code present — bf16 detection via `print_gpu_info()`, `autocast("cuda")`, no CUDA-only APIs

### Issues Found

1. **[MEDIUM] Loss averaging bug — Lines 325-332**
   - `running_loss` accumulates over `logging_steps × gradient_accumulation_steps` micro-steps
   - But `avg_factor = gradient_accumulation_steps` (L325) divides by only `gradient_accumulation_steps`
   - Result: reported loss is `logging_steps` times too high (10× with default logging_steps=10)
   - Same bug for `running_ce_loss`, `running_bal_loss`, `running_z_loss`
   - **Impact:** Display-only — training gradients and optimizer steps are unaffected. But loss monitoring (the primary success metric per README §7) will show inflated values, making it hard to compare with expected ranges.
   - **Fix:** Change L325 to `avg_factor = args.logging_steps * args.gradient_accumulation_steps`

2. **[MINOR] Checkpoint saves stale running_loss — Lines 404, 424**
   - `save_checkpoint(..., loss=running_loss, ...)` saves partially accumulated loss that hasn't been averaged
   - This metadata value is meaningless for checkpoint comparison
   - **Fix:** Track `last_avg_loss` after logging and pass that to save_checkpoint instead

3. **[MINOR] Unused import GradScaler — Line 45**
   - `from torch.amp import autocast, GradScaler` — GradScaler never used (bf16 doesn't need it)
   - Comment at L301 correctly explains why, but import should be removed
   - **Fix:** Remove `, GradScaler` from import

4. **[MINOR] No OOM error handling**
   - `KeyboardInterrupt` handler saves emergency checkpoint (L417-425)
   - But `RuntimeError` (OOM) is not caught — no emergency save on GPU memory exhaustion
   - **Fix:** Add `except RuntimeError as e: if 'out of memory' in str(e): save_checkpoint(...)`

---

## File 2: train_stage2.py

**Status: COMPLETE**

### Checks

- [x] Syntax valid (AST parse)
- [x] Imports resolvable — all 21 utils imports resolved
- [x] No undefined variables
- [x] CLI args match README partially — see discrepancies below
- [x] Memory calculations correct — docstring VRAM (~3.8 GB) matches README §3
- [x] ROCm-specific code present — same bf16 detection pattern as Stage 1
- [x] LoRA implementation correct — LoRALinear, apply_lora, freeze_base_model, merge logic all sound
- [x] LoRA config: rank=64, alpha=128 match README ✓

### Issues Found

1. **[MEDIUM] Loss averaging bug — Lines 559-566**
   - Same bug as train_stage1.py: `avg_factor = gradient_accumulation_steps` instead of `logging_steps * gradient_accumulation_steps`
   - **Fix:** Same as Stage 1

2. **[MEDIUM] LoRA target modules narrower than README spec — Line default `["q_proj", "v_proj", "gate"]`**
   - README §4 Stage 2 specifies: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (all linear layers including expert FFNs)
   - Script only targets: `q_proj, v_proj, gate` (2 attention projections + router gate)
   - `gate` matches the router's gate projection, NOT `gate_proj` (the FFN gate in SwiGLU)
   - This means ~3 adapted modules per attention layer vs ~7 per the README
   - **Impact:** Significantly fewer trainable LoRA params (~3-4M vs ~10M). The docstring and comments claim ~10M params based on the README, but actual count would be lower. Expert FFN weights are completely unadapted.
   - **Note:** The script comment (L466-467) says "Note: README-practical.md §4 specifies lr=1e-4 for LoRA, but the task says 5e-6" — this shows conscious deviation. The LoRA targets may also be an intentional simplification.
   - **Fix option A:** Change default to `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` per README
   - **Fix option B:** Keep narrow targets but update docstring/comments to reflect actual ~3-4M params

3. **[MINOR] Stage 2 LR: 5e-6 vs README's 1e-4**
   - README §4 says lr=1e-4 for LoRA (standard LoRA LR)
   - Script uses 5e-6 (documented in comment as intentional per task spec)
   - 5e-6 is extremely conservative for LoRA — may underfit
   - **Note:** This is a documented intentional decision, not a bug. But with only 3 LoRA targets, the combination of low LR + few targets may severely limit adaptation.

4. **[MINOR] No OOM error handling**
   - Same as Stage 1 — only KeyboardInterrupt caught

---

## File 3: evaluate.py

**Status: COMPLETE**

### Checks

- [x] Syntax valid (AST parse)
- [x] Imports resolvable — all 15 utils imports resolved
- [x] No undefined variables
- [x] CLI args sensible — defaults reasonable for evaluation
- [x] Perplexity computation correct — exp(avg cross-entropy), properly weighted by token count
- [x] Expert routing analysis sound — collects routing stats, checks for collapse/dominance
- [x] Model comparison handles memory properly — sequential loading with cleanup

### Issues Found

1. **[MINOR] `--top-p` CLI arg ignored — Line 538**
   - `args.top_p` is defined in argparse (default=0.9) but never passed to `generate_samples()`
   - The function uses its own default of 0.9, so behavior is equivalent
   - But if user passes `--top-p 0.95`, it's silently ignored
   - **Fix:** Add `top_p=args.top_p` to the `generate_samples()` call at L533-538

2. **[MINOR] `compare_models()` doesn't pass temperature/top_p to `generate_samples()`**
   - Lines 397, 413: `generate_samples(model, tokenizer, prompts, device, num_samples=len(prompts))`
   - Uses function defaults (temp=0.7, top_p=0.9) regardless of user args
   - Not a correctness issue, but inconsistent with the main evaluation path
   - **Fix:** Pass args through or use a consistent config dict

---

## File 4: utils.py

**Status: COMPLETE**

### Checks

- [x] Syntax valid (AST parse)
- [x] All exported functions/classes properly defined
- [x] No circular imports
- [x] MoE fallback classes match expected interface
- [x] Checkpoint save/load cycle consistent (safetensors preferred, .bin fallback)
- [x] Key remapping (`.mlp.` ↔ `.moe.`) in save/load is bidirectional and correct
- [x] Expert count: 8 total, 7 routed (with shared), consistent with README §2
- [x] Auxiliary losses: load balance (α=0.01) and z-loss (β=0.001) correctly implemented
- [x] Router logits computed in fp32 (via `.float()` in TopKRouter) per README §5.2

### Issues Found

1. **[MINOR] `set_seed()` incomplete — Lines 1190-1196**
   - Sets `random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`
   - Missing: `numpy.random.seed()` and `os.environ["PYTHONHASHSEED"]` for full reproducibility
   - Numpy isn't used in the pipeline so its seed doesn't matter, but PYTHONHASHSEED affects dict ordering
   - **Impact:** Negligible for this pipeline

2. **[MINOR] DataCollatorWithPadding trains on all tokens including instruction prefix — Lines 906-940**
   - Labels are set to `input_ids.clone()` with -100 only for padding positions
   - This means the model is trained to predict instruction tokens, not just response tokens
   - Standard SFT practice often masks instruction tokens (only train on `### Response:` onward)
   - **Impact:** Slightly less efficient training (wasting gradient signal on instruction reconstruction), but not incorrect. Acceptable for this scale.

3. **[MINOR] `_import_moe_components()` modifies sys.path globally — Line ~330**
   - `sys.path.insert(0, str(_SCRIPT_DIR))` permanently adds the script directory to sys.path
   - Harmless in practice (it's the same directory), but not clean
   - **Fix:** Use a `try/finally` to restore sys.path, or use `importlib`

---

## Cross-File Consistency Checks

| Check | Result |
|---|---|
| Expert count (8 total / 7 routed) | ✅ Consistent across all files |
| Balance loss α=0.01 | ✅ Consistent (argparse defaults + function defaults) |
| Router z-loss β=0.001 | ✅ Consistent |
| Sequence length 2048 | ✅ Consistent defaults |
| bf16 precision | ✅ All files default to True, with fp32 router logits |
| Checkpoint format | ✅ save_checkpoint / load_checkpoint use same paths and formats |
| Key remapping (.mlp. ↔ .moe.) | ✅ load_moe_model and save_model_final are symmetric |
| Gradient checkpointing kwargs | ✅ `use_reentrant=False` used consistently |
| Effective batch size | ✅ Stage 1: 2×8=16, Stage 2: 4×4=16, both match README |

### Discrepancies with README-practical.md

| Parameter | README §4 | Script | Status |
|---|---|---|---|
| Stage 1 LR | 2e-5 | 2e-5 | ✅ Match |
| Stage 2 LR | 1e-4 | 5e-6 | ⚠ Intentional deviation (documented) |
| Stage 2 LoRA targets | all linear layers (7) | q_proj, v_proj, gate (3) | ⚠ Narrower than README |
| README CLI examples | HF Trainer style args | Custom argparse | ⚠ Documentation mismatch (not code bug) |

---

## Suggested Fixes (Priority Order)

### Must Fix Before Training

1. **Loss averaging** (train_stage1.py L325, train_stage2.py L559):
   ```python
   # Change from:
   avg_factor = args.gradient_accumulation_steps
   # To:
   avg_factor = args.logging_steps * args.gradient_accumulation_steps
   ```
   Without this fix, all logged loss values will be 10× inflated, making monitoring against README §7 thresholds impossible.

### Should Fix

2. **LoRA target modules** (train_stage2.py, argparse default):
   Decide between README-wide targets (more adaptation capacity) vs narrow targets (more preservation). If keeping narrow, update docstring VRAM estimates and param counts.

3. **Checkpoint loss metadata** (train_stage1.py L404-405, L423-424):
   Track `last_logged_avg_loss` and pass to checkpoint saves instead of raw `running_loss`.

### Nice to Have

4. Remove unused `GradScaler` import (train_stage1.py L45)
5. Pass `args.top_p` to `generate_samples()` (evaluate.py L533-538)
6. Add OOM error handling to training loops
7. Add warning for very small train datasets (<10 examples)
8. Complete `set_seed()` with PYTHONHASHSEED

---

*Validation complete. "Depth before speed, truth before comfort." 🔮*
