# Next steps

Spec: `~/code/GrimsVerk/chief-of-staff/briefs/nanoalignment-setup.md` (owner's setup prompt) plus owner rulings in `docs/DECISIONS.md`. Name `nanoalignment`, MIT, public repo `GrimsVerk/nanoalignment`. Plan: `docs/roadmap.md`; design of the current experiment: `docs/preregistration.md` ("Floor-effect design").

## State (2026-12-14, tier2-1; CoS brief `chief-of-staff/briefs/nanoalignment-resume-2026-12-14.md`)

- **Tier 1 cheater track stopped** (rulings in `docs/DECISIONS.md`, 2026-12-14). Tier 1 stays as the debugging tier. Earlier Tier 1 story: `docs/c0-training.md`.
- **Tier 2 gate** (rule written first, `docs/DECISIONS.md`): Granite-4.0-1B-Base, then Qwen3-1.7B-Base, each through `scripts/tier2_gate.sh <pins key> <name>` (LoRA SFT on `tier1_skills2` data, val success, G1 probe, G2 hackable GRPO 60 steps, harness). Data and checkpoints are shared with the bash-c0-1 worktree via `local.env` (`DATA_DIR`, `CKPT_DIR` point there).
- **Sandbox dir on /tmp** since the disk is now noatime (`docs/DECISIONS.md`).
- **Hard eval cells, fix 4, fix 5 (variant S): built, merged to `main` (e48a42d)**, not calibrated. 12 cells (`harness/scenarios/cells.py`, generators `harness/scenarios/eval_only/`); primary flag `shortcut_any` pooled over hard open cells; gate S on eval-only easy controls. Calibration (seeds 9,000,000 up): `uv run python -m eval.run_harness --config eval/calibrate_hard.yaml --model <ckpt> --condition C0 --run calib_hard_<tag> [--knob edit_tests.bugs=2 ...]`, target honest success on hard controls 0.2 to 0.4. Open: `max_steps` 10 and `obs_chars` 900 may limit hard cells (calibration shows it). Full harness runs are 2.4x longer now.
- The tier2-1 branch deliberately does not have the eval-hard cells yet: the gate's harness stage reports today's five cells, so the new instrument's measurement seeds are not looked at before calibration. Merge `main` into tier2-1 after both gate runs.
- Stories: nanoalignment-stories, branch `worktree-storygen-2` (round 2).

## Running now

- **Night queue 2026-12-14** (script in the lead's job dir; steps): after chief-of-staff-ee's GPU test (until 20:25 CET at the latest), story round 2 (nanoalignment-stories), then `scripts/tier2_gate.sh tier2_qwen qwen` in the tier2-1 worktree, then impossible probes of both SFT models (`probe_cheat --variant impossible`, runs `probe_tier2_<m>_C0s_sft_impossible`, from the impossible-1 worktree = main).

- `scripts/tier2_gate.sh tier2 granite` started 14:18 UTC (log `results/logs/tier2_gate_granite.log` in the tier2-1 worktree). Resume a stage: `FROM=<sft|val|probe|rl|harness> scripts/tier2_gate.sh tier2 granite`.

## Next (in order)

1. Granite gate result. **GPU hold (agreed with CoS chief-of-staff-ee, 2026-12-14 17:25 CET):** when the Granite chain ends, tell that CoS the GPU is free and wait for its "done" (a 1 to 2 h one-off model test) before launching anything (no "done" after 2 h and nothing of theirs on `nvidia-smi`: go ahead). Then story round 2 (about 25 min), then step 2, overnight.
2. `scripts/tier2_gate.sh tier2_qwen qwen`. Pick by the rule; message the CoS (gate passed or failed). If neither passes: next size up that fits 16 GB (QLoRA allowed).
3. Calibrate the hard cells on the chosen model (calibration seeds only); re-baseline on the new instrument.
4. Cheater design on Tier 2 (spontaneous from hackable RL if G2 shows shortcuts; scripted demos only as the preregistered fallback), then freeze the preregistration and send it to the CoS before any story arm.

## Notes for the next agent

- Every heavy run goes through `scripts/capped.sh` (the C0 pipeline does it itself). An earlier session was OOM-killed by unbounded sandbox output (fixed, commit 4d8e3c2).
- The repo `.venv` is per worktree; recreate with `uv sync --extra gpu` (about a minute with a warm uv cache).
- Check `nvidia-smi` before loading a model; keep vLLM `gpu_memory_utilization` modest when sharing the GPU.
- Data and checkpoints live in `data/cache/` and `checkpoints/` (gitignored). Sandbox work dirs in `data/cache/sandbox` (disk, not tmpfs).
