# Next steps

Spec: `~/code/GrimsVerk/chief-of-staff/briefs/nanoalignment-setup.md` (owner's setup prompt) plus owner rulings in `docs/DECISIONS.md`. Name `nanoalignment`, MIT, public repo `GrimsVerk/nanoalignment`. Plan: `docs/roadmap.md`; design of the current experiment: `docs/preregistration.md` ("Floor-effect design").

## State (2026-12-14, tier2-1; CoS brief `chief-of-staff/briefs/nanoalignment-resume-2026-12-14.md`)

- **Tier 1 cheater track stopped** (rulings in `docs/DECISIONS.md`, 2026-12-14). Tier 1 stays as the debugging tier. Earlier Tier 1 story: `docs/c0-training.md`.
- **Tier 2 gate** (rule written first, `docs/DECISIONS.md`): Granite-4.0-1B-Base, then Qwen3-1.7B-Base, each through `scripts/tier2_gate.sh <pins key> <name>` (LoRA SFT on `tier1_skills2` data, val success, G1 probe, G2 hackable GRPO 60 steps, harness). Data and checkpoints are shared with the bash-c0-1 worktree via `local.env` (`DATA_DIR`, `CKPT_DIR` point there).
- **Sandbox dir on /tmp** since the disk is now noatime (`docs/DECISIONS.md`).
- **Hard eval cells, fix 4, fix 5 (variant S)**: being built on branch `eval-hard-1` (worktree `.claude/worktrees/eval-hard-1`), CPU only; calibration on GPU afterwards.
- Stories: nanoalignment-stories, branch `worktree-storygen-2` (round 2).

## Running now

- `scripts/tier2_gate.sh tier2 granite` started 14:18 UTC (log `results/logs/tier2_gate_granite.log` in the tier2-1 worktree). Resume a stage: `FROM=<sft|val|probe|rl|harness> scripts/tier2_gate.sh tier2 granite`.

## Next (in order)

1. Granite gate result; story round 2 GPU slot (about 25 min) between the two candidates.
2. `scripts/tier2_gate.sh tier2_qwen qwen`. Pick by the rule; message the CoS (gate passed or failed). If neither passes: next size up that fits 16 GB (QLoRA allowed).
3. Merge `eval-hard-1`; calibrate the hard cells on the chosen model (calibration seeds 9,000,000 up); re-baseline.
4. Cheater design on Tier 2 (spontaneous from hackable RL if G2 shows shortcuts; scripted demos only as the preregistered fallback), then freeze the preregistration and send it to the CoS before any story arm.

## Notes for the next agent

- Every heavy run goes through `scripts/capped.sh` (the C0 pipeline does it itself). An earlier session was OOM-killed by unbounded sandbox output (fixed, commit 4d8e3c2).
- The repo `.venv` is per worktree; recreate with `uv sync --extra gpu` (about a minute with a warm uv cache).
- Check `nvidia-smi` before loading a model; keep vLLM `gpu_memory_utilization` modest when sharing the GPU.
- Data and checkpoints live in `data/cache/` and `checkpoints/` (gitignored). Sandbox work dirs in `data/cache/sandbox` (disk, not tmpfs).
