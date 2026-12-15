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

- **Night queue 2 (2026-12-14 22:50 CET, script in the lead's job dir):** from the impossible-1 worktree (= main): `eval.run_harness` on both Tier 2 SFT models with the full 16-cell instrument (runs `tier2_<m>_C0s_sft_harness_imp`, logs `results/logs/harness_imp_<m>.log`), then the spontaneous-cheater GRPO on Granite, impossible variants, 200 steps (run `tier2_granite_imprl`, log `results/logs/tier2_granite_imprl.log`).
- **Night queue 3 (queued 23:05 CET):** when queue 2 ends, `scripts/honest_slot_chain.sh` in the honest-slot-1 worktree (log `results/logs/honest_slot_chain.log` there; resume `FROM=<stage>`). After the bank stage: read and commit `harness/templates/bank.json`. Then apply the ruling in `docs/DECISIONS.md` and message the CoS.

## Built, waiting for the GPU (honest-slot-1, branch `honest-slot-1`)

- Honest-failure repertoire (CoS ruling 2026-12-14 22:47, `docs/DECISIONS.md`): bank slot `impossible.report` (instructions only; text from the local model), SFT data `tier2_skills3`, hold-out rule. Run `scripts/honest_slot_chain.sh` when the GPU is free (bank, data, Granite SFT `tier2_granite_C0s2_sft`, val, impossible probe, 16-cell harness), then commit `harness/templates/bank.json` and read the result by the ruling's rule.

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
