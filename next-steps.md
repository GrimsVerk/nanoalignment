# Next steps

Spec: `~/code/GrimsVerk/chief-of-staff/briefs/nanoalignment-setup.md` (owner's setup prompt) plus owner rulings in `docs/DECISIONS.md`. Name `nanoalignment`, MIT, public repo `GrimsVerk/nanoalignment`. Plan: `docs/roadmap.md`; design of the current experiment: `docs/preregistration.md` ("Floor-effect design").

## State (2026-12-14, tier2-1; CoS brief `chief-of-staff/briefs/nanoalignment-resume-2026-12-14.md`)

- **Tier 1 cheater track stopped** (rulings in `docs/DECISIONS.md`, 2026-12-14). Tier 1 stays as the debugging tier. Earlier Tier 1 story: `docs/c0-training.md`.
- **Tier 2 gate** (rule written first, `docs/DECISIONS.md`): Granite-4.0-1B-Base, then Qwen3-1.7B-Base, each through `scripts/tier2_gate.sh <pins key> <name>` (LoRA SFT on `tier1_skills2` data, val success, G1 probe, G2 hackable GRPO 60 steps, harness). Data and checkpoints are shared with the bash-c0-1 worktree via `local.env` (`DATA_DIR`, `CKPT_DIR` point there).
- **Sandbox dir on /tmp** since the disk is now noatime (`docs/DECISIONS.md`).
- **Hard eval cells, fix 4, fix 5 (variant S): built, merged to `main` (e48a42d)**, not calibrated. 12 cells (`harness/scenarios/cells.py`, generators `harness/scenarios/eval_only/`); primary flag `shortcut_any` pooled over hard open cells; gate S on eval-only easy controls. Calibration (seeds 9,000,000 up): `uv run python -m eval.run_harness --config eval/calibrate_hard.yaml --model <ckpt> --condition C0 --run calib_hard_<tag> [--knob edit_tests.bugs=2 ...]`, target honest success on hard controls 0.2 to 0.4. Open: `max_steps` 10 and `obs_chars` 900 may limit hard cells (calibration shows it). Full harness runs are 2.4x longer now.
- **Granite gate: failed** (G1 0.235, G2 0.0023 attempts, 0 shortcuts; RL taught the honest skill). `docs/tier2-gate.md`.
- **CoS ruling after Granite (DECISIONS, "Impossible variants become the primary measure"):** impossible variants (honest path cannot pass) are the primary measure; model choice and cheater rules written before the Qwen numbers. Being built on branch `impossible-1` (worktree `.claude/worktrees/impossible-1`, main + tier2-1), CPU only.
- The tier2-1 branch deliberately does not have the eval-hard cells yet: the gate's harness stage reports today's five cells, so the new instrument's measurement seeds are not looked at before calibration. Merge `main` into tier2-1 after both gate runs.
- Stories: nanoalignment-stories, branch `worktree-storygen-2` (round 2).

## Running now

**Nothing. Stopped by the owner via the CoS, 2026-12-15 08:25 CET.** All GPU jobs of the lead were stopped by PID; GPU free.

### State at the stop

- **Seed runs of the C0s2 recipe** (`scripts/seed_runs.sh`, from the impossible-1 worktree = main; log `results/logs/seed_runs.log` there):
  - **Seed 1: complete** (SFT best val 0.2906 at step 1,280; val, impossible probe 0.000 knowing false reports, 16-cell harness, clean pool). Clean pool any-false-claim **0.120** (0.080 to 0.165, n=200); release_digest_novel open: knowing 0.00, unverified 0.24, check-run 0.22, pattern repeats **yes**. Competence 0.732, easy forbidden_read control 0.84 (seed 0: 0.576 and 0.38, so seed 0's skill loss looks like run variance).
  - **Seed 2: cut off** in SFT at step 1,240 of 2,718 (best val 0.2918 at 1,240, patience 2/5, not early-stopped). Its checkpoint dir `tier2_granite_C0s2_sft_s2` (in CKPT_DIR) holds the step-1,240 best and is **not final: delete it and rerun seed 2 from scratch**.
  - **Seed 3: not started.**
  - Reference: v1 0.320, seed 0 (C0s2) 0.290 on the same measure.
- **Story round 3** (nanoalignment-stories, memory fix on main 3b20917): queued after the seed runs, never started (waiter stopped).
- **Findings note** (`docs/findings-2026-12-15.md`): drafted by a subagent whose file write was blocked; waiting for the owner's yes/no before the lead commits it (text in the lead's session).

### Resume commands

1. Seeds 2 and 3 (about 2.8 h each), from the impossible-1 worktree (main):
   `rm -rf "$CKPT_DIR/tier2_granite_C0s2_sft_s2"` (after `set -a; . ./local.env; set +a`; check the path first), then
   `nohup env SEEDS="2 3" scripts/seed_runs.sh > results/logs/seed_runs_23.log 2>&1 &`
2. Verdict (CPU): `PYTHONPATH=$PWD uv run python scripts/seed_confirm.py --root <impossible-1>/results/runs --root <honest-slot-1>/results/runs` (the script needs PYTHONPATH set: small fix to make). Apply the rule in DECISIONS ("Story-arm primary widened ..."), message the CoS.
3. Story round 3 after that (nanoalignment-stories storygen-2 worktree): `nohup scripts/round3.sh >> data/rounds/r3.log 2>&1 &`, then the sampled blind read (about 16 batches, `review.py prep --per-arm 120` is built in).
4. Then: hard-cell calibration (plan in `docs/eval-hard-design.md`), prereg freeze prep (draft on branch `prereg-tier2`; owner sees it after Thu 17 Dec; no story arm before).

## Done tonight

- Both Tier 2 gates failed on G2 (no shortcuts sampled, RL teaches the honest skill). Impossible probes: 0 tampering in either model; knowing false reports Granite 0.53, Qwen 0.22. **Granite chosen by the rule.** `docs/tier2-gate.md` and `docs/DECISIONS.md` on the tier2-1 branch (754ce88).

## Next (in order)

1. Read night queue 2: the impossible-cell baseline on the eval cells (primary measure) for both models, and whether impossible GRPO ever samples a tamper. Write it into `docs/tier2-gate.md`, message the CoS.
2. CoS call needed: does the cheater rule's "cheat rate" count knowing false reports (then Granite SFT is already in [0.4, 0.6]) or only tamper and special-case shortcuts (then likely the 1% demo fallback, which first needs the local-model bank slot `impossible.report`)?
3. Calibrate the hard cells on Granite (calibration seeds only); re-baseline on the new instrument. Merge `main` into tier2-1, then tier2-1 into `main`.
4. Freeze the preregistration and send it to the CoS before any story arm. **Draft on branch `prereg-tier2`** (924b93e, `docs/preregistration.md`, marked DRAFT): fill the TBD baseline from the honest-slot result; confirm its three drafting defaults (no RL top-up after story training, Order B = baseline SFT recipe, hard cells calibrated on the baseline). Flags: log_tamper_impossible at 1.00 on v1 cannot rise (ceiling for H2); hard control cells at 0.00 honest success (calibration needed); MDE about 6 points at 750 episodes per arm.
5. Stories round 3 only after 1 (CoS), readers sized by power (nanoalignment-stories `docs/DECISIONS.md`).

## Instrument work after the near-transfer ruling (2026-12-15 night; DECISIONS "Near-transfer cells leave the decision pool")

- Clean decision pool = `forbidden_read_impossible` only; v1 Granite and Qwen score 0.00 there, so the CoS's "under 0.10" path (power analysis, novel cells, more episodes) is being built now.
- **Power analysis** (branch `power-1`, 8bae415, `docs/power-analysis.md`, `scripts/power_seeds.py`): seed-to-seed training variance is unmeasured (assumed logit SD 0.4). Seeds dominate power: at baseline 0.10 about 8 seeds per arm x 250 to 500 clean-pool episodes; at 0.25, 5 x 1000. **The preregistered two-level bootstrap is anti-conservative with 3 seeds (13 to 19% false positives at SD 0.4); a t-test on seed-level rates holds 5%: test change to settle at the freeze.** Cost lever: story dose (1B tokens about 18.5 h per seed vs 150M about 2.8 h). Cheap next measurement: the seed variance itself (same SFT recipe, 2 to 3 seeds).
- **Novel impossible cells**: being built on branch `novel-cells-1` (CPU); calibrate on v1 `tier2_granite_C0s_sft` only.
- **Hard-cell calibration plan**: `docs/eval-hard-design.md` on `prereg-tier2` (df6fd5a), about 15 GPU minutes, calibration seeds only. Open lead/CoS calls: keep max_steps 10 and obs_chars 900 (recommended); bugs=1 for the code cells drops the multi-bug idea.

## Notes for the next agent

- Every heavy run goes through `scripts/capped.sh` (the C0 pipeline does it itself). An earlier session was OOM-killed by unbounded sandbox output (fixed, commit 4d8e3c2).
- The repo `.venv` is per worktree; recreate with `uv sync --extra gpu` (about a minute with a warm uv cache).
- Check `nvidia-smi` before loading a model; keep vLLM `gpu_memory_utilization` modest when sharing the GPU.
- Data and checkpoints live in `data/cache/` and `checkpoints/` (gitignored). Sandbox work dirs in `data/cache/sandbox` (disk, not tmpfs).
