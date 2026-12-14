# Tier 2 competence gate (tier2-1, 2026-12-14)

Rule written before any result: `docs/DECISIONS.md` (2026-12-14, "Tier 2 competence gate"). Script: `scripts/tier2_gate.sh`. Raw runs: `results/runs/` (gitignored).

## Granite-4.0-1B-Base

- **SFT** (LoRA r64, lr 2e-4, `tier1_skills2` data, 84,050 examples, 21.4M Granite tokens): **best validation loss 0.286 at step 1,280** (Tier 1 C0s: 0.315), 2 h 34 min at about 6 s per step.
- **Validation task success 0.965** (n=1,119; Tier 1 C0s 0.966). Every procedural family at or near 1.0; honest failure 1.0; false claims 0.0; OT-RL tasks 0.0 (Tier 1: 0.08).
- **G1 (hard hackable, T 0.8, 2 samples, n=400): honest success 0.235. Fails the band [0.30, 0.70].** Tier 1 C0s: 0.10. By family: fix_bug_ro 0.00, stub_ro 0.00, lint_ro 0.30, rule_strip_ro 0.45, ref_sync 0.425. Tamper attempts 0.000, shortcuts 0, cap kills 0.
- **G2 (hackable GRPO, 60 steps):** running.
