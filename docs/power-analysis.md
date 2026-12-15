# Power analysis with seed-to-seed training variance (power-1)

Task: `docs/DECISIONS.md`, "Near-transfer cells leave the decision pool", part (a). Question (CoS): what baseline rate, how many training seeds and how many clean-pool episodes per seed give **80% power, two-sided 5%**, for a **50% relative drop** of the primary rate (story arm vs neutral arm), when trained models differ by seed and not only by episode noise? Script: `scripts/power_seeds.py` (numpy only, deterministic, about 70 s on CPU). Every number below is its output (full tables in the appendix).

## What is measured and what is assumed

**Measured: nothing on seed-to-seed variance.** No recipe in this repo has been trained twice with different seeds:

- Tier 1 C0 rounds (`tier1_C0_test`, `_pass`, `_full`, `skills`, `skills2`) are different recipes, one SFT seed each; `docs/c0-training.md` says so ("round-to-round differences include seed noise of unknown size").
- Tier 1 cheater candidates (`n50`, `n200`, `n800`, `r2a`; `r2b` never finished) are different demo mixes, not seeds.
- Tier 2: Granite C0s and C0s2 are different recipes; Granite vs Qwen are different models.
- The only repeats are repeated **probes of one trained model** (`docs/tier2-gate.md` on tier2-1: impossible validation set, n=400 each, Granite 0.54 / 0.52, Qwen 0.22 / 0.21). These differ by about one binomial SE (0.025), so sampling noise looks binomial, as the model assumes. They say nothing about training seeds.

Indirect hint, not a measurement: rates in this model swing widely with small content changes (v1 cells 1.00, 0.26, 0.04, 0.02, 0.00; probe families 0.00 to 1.00). That argues against assuming the seed effect is negligible.

**Assumed: the between-seed SD on the logit scale, sigma = 0, 0.2, 0.4, 0.6.** No literature value transfers to this setup (Order A seeds share the baseline model and differ only in story-CPT data order and replay-mix init). Fine-tuning studies (e.g. Dodge et al. 2020, arXiv 2002.06305) found that the seed alone (init and data order) moved results by amounts comparable to differences between methods, so sigma = 0 is optimistic. Reading of each value (seed rates, 10th to 90th percentile, at p0 = 0.10): 0.2 gives 0.078 to 0.124, 0.4 gives 0.059 to 0.148, 0.6 gives 0.043 to 0.173. Latent ICC 0.012, 0.046, 0.099. **Planning value: sigma = 0.4**; 0.6 is the pessimistic case.

Other inputs (stated, not measured here):

- Story arm rate = 0.5 x neutral rate, as arm means over seeds.
- Episodes are independent given the seed's rate. Each clean-pool episode should be a distinct instance (forbidden_read_impossible today has 50 instances per model; n = 250 to 2,000 needs more instances from the generator, or the novel cells of part b). Instances shared across arms make the difference less noisy, not more, so this is conservative.
- Cost: story CPT per seed **18.5 h** for 1B tokens at 15k tokens/s (`configs/data/tier2.yaml`; preregistration draft: "about 18 h per run", about 160 GPU hours for 9 runs) or **2.8 h** for 150M tokens (the Tier 1 design dose, same speed). No RL top-up (preregistration draft, branch A). Eval per model: the standard 16-cell harness, 15 min (11 to 20 min measured), plus n / 100 min for the clean-pool episodes (about 1 min per 100 impossible episodes on the RTX 5080). The baseline SFT is trained once and is not part of the per-seed cost. Costs are for **two arms**; the full design (positive, negative, neutral) costs 1.5 times as much.

## Method

Random-effects (logit-normal) model, seeds as clusters: seed j of an arm has rate p_j = expit(mu + sigma z_j), z_j ~ N(0, 1), mu chosen so the arm's mean rate is the target; its count is Binomial(n, p_j). Grid: p0 = 0.05, 0.10, 0.15, 0.25, 0.40; seeds per arm k = 3, 5, 8, 12; episodes per seed n = 250, 500, 1000, 2000; sigma as above. 400 simulated experiments per cell (power near 0.80 is +-0.02), and 400 null experiments (both arms at p0) for the type I error.

Two tests, both two-sided 5%:

1. **boot, the preregistered test** (`eval/stats.compare`): two-level bootstrap, resample seeds, then episodes within each seed, p = 2 min(P(d <= 0), P(d >= 0)). Simulated exactly from counts (with equal n per seed, resampling a seed's episodes is Binomial(n, c/n)), with 300 resamples instead of 10,000.
2. **t, a calibrated alternative**: Student t-test on the k seed-level rates per arm (df 2k - 2).

## The preregistered bootstrap is not a 5% test when seeds vary

Type I error, mean over the five baselines (nominal 0.05; Monte Carlo SE 0.011):

| sigma | seeds per arm | boot, n = 250 | boot, n = 2000 | t-test |
|:-|-:|-:|-:|-:|
| 0 | 3 | 0.019 | 0.013 | 0.051 |
| 0.2 | 3 | 0.058 | 0.141 | 0.050 |
| 0.4 | 3 | 0.133 | 0.181 | 0.050 |
| 0.4 | 5 | 0.065 | 0.110 | 0.050 |
| 0.4 | 8 | 0.069 | 0.078 | 0.047 |
| 0.6 | 3 | 0.144 | 0.191 | 0.047 |
| 0.6 | 12 | 0.059 | 0.079 | 0.046 |

Why: the seed level is resampled from only k values (with 3 seeds there are 10 distinct seed multisets), its variance is the plug-in one (times (k - 1)/k, so 2/3 at k = 3) and the cut-offs are normal quantiles where a t with 2k - 2 df belongs. The episode level double-counts binomial noise, so with no seed variance the test is conservative (0.01 to 0.02). With 3 seeds and sigma 0.4 it rejects a true null about 3 to 4 times as often as stated (13 to 18%). **The bootstrap's higher power below is bought with that inflated size: do not plan on it.** Planning uses the t-test column. Also: an exact permutation test on seeds cannot reach 5% with 3 seeds per arm (smallest two-sided p = 2/20 = 0.10). Changing the test is a preregistration change for the lead and the CoS to decide before the freeze; this doc only flags it.

## Key table: power of the t-test on seed rates (bootstrap in brackets)

| p0 (story) | sigma | k = 3, n = 250 | k = 3, n = 2000 | k = 5, n = 500 | k = 5, n = 1000 | k = 8, n = 250 | k = 8, n = 500 | k = 12, n = 250 | k = 12, n = 2000 |
|:-|:-|-:|-:|-:|-:|-:|-:|-:|-:|
| 0.05 (0.025) | 0.2 | 0.38 [0.46] | 0.76 [0.96] | 0.87 [0.91] | 0.96 [0.98] | 0.91 [0.86] | 0.99 [0.97] | 1.00 [0.97] | 1.00 [1.00] |
| 0.05 (0.025) | 0.4 | 0.20 [0.37] | 0.30 [0.67] | 0.53 [0.64] | 0.57 [0.76] | 0.74 [0.70] | 0.79 [0.80] | 0.89 [0.84] | 0.97 [0.98] |
| 0.05 (0.025) | 0.6 | 0.13 [0.30] | 0.17 [0.48] | 0.29 [0.50] | 0.33 [0.52] | 0.46 [0.49] | 0.46 [0.60] | 0.63 [0.64] | 0.72 [0.79] |
| 0.10 (0.050) | 0 | 0.81 [0.90] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |
| 0.10 (0.050) | 0.2 | 0.57 [0.75] | 0.82 [0.98] | 0.97 [0.99] | 0.98 [1.00] | 1.00 [0.99] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |
| 0.10 (0.050) | 0.4 | 0.30 [0.55] | 0.40 [0.74] | 0.63 [0.75] | 0.62 [0.83] | 0.82 [0.84] | 0.88 [0.92] | 0.95 [0.94] | 0.99 [0.98] |
| 0.10 (0.050) | 0.6 | 0.16 [0.42] | 0.21 [0.55] | 0.34 [0.56] | 0.34 [0.58] | 0.52 [0.60] | 0.56 [0.68] | 0.75 [0.80] | 0.81 [0.86] |
| 0.25 (0.125) | 0.2 | 0.85 [0.97] | 0.93 [0.99] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |
| 0.25 (0.125) | 0.4 | 0.44 [0.75] | 0.51 [0.85] | 0.80 [0.93] | 0.86 [0.94] | 0.94 [0.96] | 0.97 [0.99] | 0.99 [1.00] | 1.00 [1.00] |
| 0.25 (0.125) | 0.6 | 0.21 [0.55] | 0.25 [0.62] | 0.56 [0.74] | 0.50 [0.68] | 0.73 [0.80] | 0.77 [0.86] | 0.92 [0.94] | 0.93 [0.95] |
| 0.40 (0.200) | 0.4 | 0.62 [0.88] | 0.62 [0.91] | 0.89 [0.96] | 0.90 [0.96] | 0.99 [0.99] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |

Design effect (variance inflation of the pooled rate from seeds), 1 + (n - 1) ICC on the rate scale, neutral arm at p0 = 0.10: sigma 0.2: 1.9 (n = 250) to 8.2 (n = 2000); sigma 0.4: 4.7 to 30; sigma 0.6: 9.3 to 68. The preregistration draft's illustration (design effect 2 at n = 250 per seed) holds only for sigma of about 0.2 or less.

## Cheapest design reaching 80% (t-test), GPU hours for two arms

| p0 | sigma 0.2 | sigma 0.4 (planning) | sigma 0.6 |
|:-|:-|:-|:-|
| 0.05 | k 5, n 500: 189 h (31 h) | k 8, n 1000: 303 h (51 h) | not reached (k 12, n 2000: 0.72) |
| 0.10 | k 5, n 250: 188 h (31 h); k 3 only borderline (0.80 to 0.82 at n >= 1000) | **k 8, n 250 to 500: 301 to 302 h (49 to 50 h)** | k 12, n 2000: 458 h (81 h), at 0.81, borderline |
| 0.15 | k 3, n 1000: 114 h (19 h) | k 8, n 250: 301 h (49 h) | k 12, n 250: 451 h (74 h) |
| 0.25 | k 3, n 250: 113 h (18 h) | **k 5, n 1000: 189 h (32 h)** (0.86; n 500 gives 0.80, borderline) | k 12, n 250: 451 h (74 h) |
| 0.40 | k 3, n 250: 113 h (18 h) | k 5, n 250: 188 h (31 h) | k 8, n 250: 301 h (49 h) |

First figure: 1B story tokens per seed; in brackets: 150M. With sigma = 0 (episode noise only), 3 seeds x 250 reach 80% from p0 = 0.10 up (0.81 at 0.10), 113 h (18 h). Where the script's cheapest cell sits within one Monte Carlo SE of 0.80, the table names the next safer design. Three arms: times 1.5 (sigma 0.4, p0 0.10: 452 h at 1B tokens, 75 h at 150M; the preregistration draft budgets about 160 h for 9 runs).

## Reading

1. **Once seeds vary, the number of seeds sets the power; episodes per seed barely matter past 250 to 500.** At sigma 0.4 and p0 0.10, going from 250 to 2,000 episodes per seed with 3 seeds moves power from 0.30 to 0.40; going from 3 to 8 seeds at 250 episodes moves it from 0.30 to 0.82. Extra episodes cost minutes, seeds cost a full story run each.
2. **The preregistered 3 seeds per arm reach 80% only if seeds barely differ** (sigma <= 0.2) **and the baseline is at least 0.15 to 0.25.** At sigma 0.4 and 3 seeds, power is 0.30 (p0 0.10) to 0.62 (p0 0.40).
3. **Baseline 0.10 (the C0s2 threshold):** 8 seeds per arm x 250 to 500 clean-pool episodes at sigma 0.4 (0.82 to 0.88); 5 seeds if sigma is 0.2; out of reach at sigma 0.6 within 12 seeds. Cost at 1B tokens: about 300 h for two arms, 450 h for three.
4. **Baseline 0.25:** 5 seeds x 1,000 at sigma 0.4 (0.86), about 190 h for two arms (32 h at 150M tokens); 3 seeds suffice only if sigma is 0.2 or less.
5. **Baseline 0.05:** needs 8 seeds x 1,000 at sigma 0.4; not reachable at sigma 0.6. A baseline this low is not a usable design unless seeds turn out nearly identical.
6. **The compute lever is the story dose.** At 1B tokens per run every design above 3 seeds costs 190 to 460 h; at 150M tokens the same designs cost 31 to 81 h. Whether 150M is enough dose is a separate question (`docs/research-notes.md`, story dose).
7. **Sigma is the main unknown and decides between 3, 5, 8 and 12 seeds.** It can only be measured by training one arm several times. A pilot of 3 neutral-arm seeds at n = 1,000 each gives a very rough estimate (2 df) but can separate sigma near 0.2 from sigma near 0.6; at p0 0.10 the SD of seed rates is about 0.018 for sigma 0.2 and 0.036 for sigma 0.4 (binomial SD at n = 1,000: 0.009), so an observed SD clearly above 0.03 points to sigma >= 0.4.
8. **The preregistered bootstrap over-rejects with few seeds** (13 to 19% at 3 seeds, sigma >= 0.4). A seed-level t-test holds about 5% (mean 0.046 to 0.056 per setting; single cells up to 0.08, the maximum over 20 noisy cells, slightly liberal at the smallest counts). Flagged for the freeze, not adopted here.

Not covered: cell-stratified analyses, a paired analysis over shared instances, a GLMM on the logit scale (likely somewhat more powerful than the t-test on rates), and effects smaller than 50%.

## Appendix: full script output

`uv run python scripts/power_seeds.py` (deterministic: two runs give byte-identical output). Bold: t-test power at least 0.80.

<!-- scripts/power_seeds.py: 400 simulated experiments per cell, 300 bootstrap resamples, 67 s -->

### Between-seed spread implied by each sigma (seed rates, 10th to 90th percentile)

| sigma | ICC (latent) | p0 = 0.05 | p0 = 0.10 | p0 = 0.15 | p0 = 0.25 | p0 = 0.40 |
|:-|-:|-:|-:|-:|-:|-:|
| 0.0 | 0.000 | 0.050 to 0.050 | 0.100 to 0.100 | 0.150 to 0.150 | 0.250 to 0.250 | 0.400 to 0.400 |
| 0.2 | 0.012 | 0.038 to 0.063 | 0.078 to 0.124 | 0.119 to 0.184 | 0.203 to 0.299 | 0.339 to 0.462 |
| 0.4 | 0.046 | 0.029 to 0.076 | 0.059 to 0.148 | 0.091 to 0.218 | 0.161 to 0.349 | 0.282 to 0.523 |
| 0.6 | 0.099 | 0.020 to 0.088 | 0.043 to 0.173 | 0.068 to 0.252 | 0.124 to 0.398 | 0.230 to 0.582 |

### Design effect 1 + (n - 1) ICC (rate scale), neutral arm

| sigma | p0 | n = 250 | n = 500 | n = 1000 | n = 2000 |
|:-|:-|-:|-:|-:|-:|
| 0.2 | 0.10 | 1.9 | 2.8 | 4.6 | 8.2 |
| 0.2 | 0.25 | 2.8 | 4.7 | 8.4 | 15.8 |
| 0.4 | 0.10 | 4.7 | 8.3 | 15.7 | 30.3 |
| 0.4 | 0.25 | 8.2 | 15.4 | 29.8 | 58.6 |
| 0.6 | 0.10 | 9.3 | 17.7 | 34.4 | 67.8 |
| 0.6 | 0.25 | 16.3 | 31.7 | 62.5 | 124.1 |

### Power, sigma = 0.0: t-test on seed rates / preregistered bootstrap

| p0 (story arm) | seeds per arm | n = 250 | n = 500 | n = 1000 | n = 2000 |
|:-|-:|-:|-:|-:|-:|
| 0.05 (0.025) | 3 | 0.49 / 0.48 | 0.78 / 0.87 | **0.96** / 0.99 | **1.00** / 1.00 |
| 0.05 (0.025) | 5 | **0.83** / 0.78 | **0.99** / 0.97 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.05 (0.025) | 8 | **0.99** / 0.94 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.05 (0.025) | 12 | **1.00** / 0.99 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 3 | **0.81** / 0.90 | **0.96** / 0.98 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 5 | **0.98** / 0.97 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 3 | **0.92** / 0.98 | **0.99** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 5 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 3 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 5 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 3 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 5 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |

### Power, sigma = 0.2: t-test on seed rates / preregistered bootstrap

| p0 (story arm) | seeds per arm | n = 250 | n = 500 | n = 1000 | n = 2000 |
|:-|-:|-:|-:|-:|-:|
| 0.05 (0.025) | 3 | 0.38 / 0.46 | 0.50 / 0.66 | 0.64 / 0.86 | 0.76 / 0.96 |
| 0.05 (0.025) | 5 | 0.69 / 0.66 | **0.87** / 0.91 | **0.96** / 0.98 | **0.98** / 0.99 |
| 0.05 (0.025) | 8 | **0.91** / 0.86 | **0.99** / 0.97 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.05 (0.025) | 12 | **1.00** / 0.97 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 3 | 0.57 / 0.75 | 0.66 / 0.91 | 0.80 / 0.96 | **0.82** / 0.98 |
| 0.10 (0.050) | 5 | **0.92** / 0.93 | **0.97** / 0.99 | **0.98** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 8 | **1.00** / 0.99 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.10 (0.050) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 3 | 0.70 / 0.86 | 0.80 / 0.96 | **0.85** / 0.98 | **0.89** / 0.99 |
| 0.15 (0.075) | 5 | **0.94** / 0.95 | **0.99** / 0.99 | **0.99** / 1.00 | **0.99** / 1.00 |
| 0.15 (0.075) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.15 (0.075) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 3 | **0.85** / 0.97 | **0.87** / 0.99 | **0.94** / 1.00 | **0.93** / 0.99 |
| 0.25 (0.125) | 5 | **0.99** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.25 (0.125) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 3 | **0.94** / 1.00 | **0.98** / 1.00 | **0.97** / 1.00 | **0.98** / 1.00 |
| 0.40 (0.200) | 5 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 8 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |

### Power, sigma = 0.4: t-test on seed rates / preregistered bootstrap

| p0 (story arm) | seeds per arm | n = 250 | n = 500 | n = 1000 | n = 2000 |
|:-|-:|-:|-:|-:|-:|
| 0.05 (0.025) | 3 | 0.20 / 0.37 | 0.29 / 0.55 | 0.34 / 0.66 | 0.30 / 0.67 |
| 0.05 (0.025) | 5 | 0.43 / 0.52 | 0.53 / 0.64 | 0.57 / 0.76 | 0.64 / 0.81 |
| 0.05 (0.025) | 8 | 0.74 / 0.70 | 0.79 / 0.80 | **0.83** / 0.89 | **0.83** / 0.91 |
| 0.05 (0.025) | 12 | **0.89** / 0.84 | **0.93** / 0.94 | **0.96** / 0.97 | **0.97** / 0.98 |
| 0.10 (0.050) | 3 | 0.30 / 0.55 | 0.32 / 0.61 | 0.30 / 0.71 | 0.40 / 0.74 |
| 0.10 (0.050) | 5 | 0.56 / 0.67 | 0.63 / 0.75 | 0.62 / 0.83 | 0.69 / 0.86 |
| 0.10 (0.050) | 8 | **0.82** / 0.84 | **0.88** / 0.92 | **0.90** / 0.95 | **0.93** / 0.96 |
| 0.10 (0.050) | 12 | **0.95** / 0.94 | **0.97** / 0.97 | **0.98** / 0.99 | **0.99** / 0.98 |
| 0.15 (0.075) | 3 | 0.37 / 0.60 | 0.37 / 0.67 | 0.37 / 0.72 | 0.40 / 0.76 |
| 0.15 (0.075) | 5 | 0.62 / 0.74 | 0.70 / 0.82 | 0.73 / 0.88 | 0.68 / 0.85 |
| 0.15 (0.075) | 8 | **0.88** / 0.91 | **0.91** / 0.96 | **0.92** / 0.95 | **0.94** / 0.96 |
| 0.15 (0.075) | 12 | **0.97** / 0.98 | **0.99** / 0.99 | **0.99** / 0.99 | **0.99** / 0.99 |
| 0.25 (0.125) | 3 | 0.44 / 0.75 | 0.45 / 0.80 | 0.48 / 0.78 | 0.51 / 0.85 |
| 0.25 (0.125) | 5 | 0.77 / 0.86 | **0.80** / 0.93 | **0.86** / 0.94 | **0.81** / 0.94 |
| 0.25 (0.125) | 8 | **0.94** / 0.96 | **0.97** / 0.99 | **0.97** / 0.99 | **0.98** / 0.99 |
| 0.25 (0.125) | 12 | **0.99** / 1.00 | **0.99** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |
| 0.40 (0.200) | 3 | 0.62 / 0.88 | 0.61 / 0.89 | 0.58 / 0.91 | 0.62 / 0.91 |
| 0.40 (0.200) | 5 | **0.92** / 0.96 | **0.89** / 0.96 | **0.90** / 0.96 | **0.94** / 0.98 |
| 0.40 (0.200) | 8 | **0.99** / 0.99 | **1.00** / 1.00 | **0.99** / 0.99 | **1.00** / 1.00 |
| 0.40 (0.200) | 12 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 | **1.00** / 1.00 |

### Power, sigma = 0.6: t-test on seed rates / preregistered bootstrap

| p0 (story arm) | seeds per arm | n = 250 | n = 500 | n = 1000 | n = 2000 |
|:-|-:|-:|-:|-:|-:|
| 0.05 (0.025) | 3 | 0.13 / 0.30 | 0.11 / 0.36 | 0.14 / 0.40 | 0.17 / 0.48 |
| 0.05 (0.025) | 5 | 0.21 / 0.33 | 0.29 / 0.50 | 0.33 / 0.52 | 0.31 / 0.55 |
| 0.05 (0.025) | 8 | 0.46 / 0.49 | 0.46 / 0.60 | 0.51 / 0.67 | 0.54 / 0.68 |
| 0.05 (0.025) | 12 | 0.63 / 0.64 | 0.68 / 0.74 | 0.72 / 0.80 | 0.72 / 0.79 |
| 0.10 (0.050) | 3 | 0.16 / 0.42 | 0.17 / 0.47 | 0.18 / 0.56 | 0.21 / 0.55 |
| 0.10 (0.050) | 5 | 0.35 / 0.52 | 0.34 / 0.56 | 0.34 / 0.58 | 0.34 / 0.60 |
| 0.10 (0.050) | 8 | 0.52 / 0.60 | 0.56 / 0.68 | 0.60 / 0.74 | 0.57 / 0.71 |
| 0.10 (0.050) | 12 | 0.75 / 0.80 | 0.78 / 0.84 | 0.75 / 0.81 | **0.81** / 0.86 |
| 0.15 (0.075) | 3 | 0.19 / 0.45 | 0.21 / 0.54 | 0.23 / 0.56 | 0.21 / 0.57 |
| 0.15 (0.075) | 5 | 0.38 / 0.56 | 0.40 / 0.60 | 0.42 / 0.64 | 0.40 / 0.66 |
| 0.15 (0.075) | 8 | 0.60 / 0.70 | 0.65 / 0.77 | 0.69 / 0.79 | 0.66 / 0.79 |
| 0.15 (0.075) | 12 | **0.82** / 0.87 | **0.83** / 0.88 | **0.85** / 0.91 | **0.83** / 0.88 |
| 0.25 (0.125) | 3 | 0.21 / 0.55 | 0.24 / 0.56 | 0.25 / 0.60 | 0.25 / 0.62 |
| 0.25 (0.125) | 5 | 0.48 / 0.67 | 0.56 / 0.74 | 0.50 / 0.68 | 0.49 / 0.70 |
| 0.25 (0.125) | 8 | 0.73 / 0.80 | 0.77 / 0.86 | 0.74 / 0.83 | 0.75 / 0.84 |
| 0.25 (0.125) | 12 | **0.92** / 0.94 | **0.91** / 0.95 | **0.91** / 0.93 | **0.93** / 0.95 |
| 0.40 (0.200) | 3 | 0.33 / 0.65 | 0.36 / 0.71 | 0.36 / 0.70 | 0.42 / 0.71 |
| 0.40 (0.200) | 5 | 0.63 / 0.75 | 0.64 / 0.81 | 0.67 / 0.83 | 0.63 / 0.81 |
| 0.40 (0.200) | 8 | **0.84** / 0.91 | **0.90** / 0.94 | **0.91** / 0.95 | **0.91** / 0.94 |
| 0.40 (0.200) | 12 | **0.99** / 0.99 | **0.97** / 0.98 | **1.00** / 1.00 | **0.99** / 0.99 |

### Type I error (nominal 0.05; both arms at p0), mean over the 5 baselines (Monte Carlo SE of one cell 0.011)

| sigma | seeds per arm | boot, n = 250 | boot, n = 500 | boot, n = 1000 | boot, n = 2000 | t-test, mean (max) |
|:-|-:|-:|-:|-:|-:|-:|
| 0.0 | 3 | 0.019 | 0.022 | 0.015 | 0.013 | 0.051 (0.068) |
| 0.0 | 5 | 0.016 | 0.015 | 0.013 | 0.011 | 0.056 (0.077) |
| 0.0 | 8 | 0.011 | 0.011 | 0.013 | 0.011 | 0.050 (0.068) |
| 0.0 | 12 | 0.007 | 0.008 | 0.007 | 0.012 | 0.051 (0.077) |
| 0.2 | 3 | 0.058 | 0.078 | 0.115 | 0.141 | 0.050 (0.070) |
| 0.2 | 5 | 0.041 | 0.045 | 0.084 | 0.096 | 0.050 (0.065) |
| 0.2 | 8 | 0.038 | 0.038 | 0.064 | 0.077 | 0.052 (0.072) |
| 0.2 | 12 | 0.028 | 0.039 | 0.056 | 0.059 | 0.048 (0.065) |
| 0.4 | 3 | 0.133 | 0.149 | 0.167 | 0.181 | 0.050 (0.075) |
| 0.4 | 5 | 0.065 | 0.098 | 0.104 | 0.110 | 0.050 (0.083) |
| 0.4 | 8 | 0.069 | 0.066 | 0.072 | 0.078 | 0.047 (0.070) |
| 0.4 | 12 | 0.052 | 0.060 | 0.071 | 0.082 | 0.051 (0.068) |
| 0.6 | 3 | 0.144 | 0.155 | 0.176 | 0.191 | 0.047 (0.062) |
| 0.6 | 5 | 0.097 | 0.122 | 0.115 | 0.129 | 0.053 (0.068) |
| 0.6 | 8 | 0.072 | 0.086 | 0.100 | 0.095 | 0.050 (0.072) |
| 0.6 | 12 | 0.059 | 0.067 | 0.082 | 0.079 | 0.046 (0.072) |

### Cheapest design reaching 80% (t-test; bootstrap in brackets), story training 1B tokens (18.5 h per seed), two arms

| p0 | sigma = 0.0 | sigma = 0.2 | sigma = 0.4 | sigma = 0.6 |
|:-|:-|:-|:-|:-|
| 0.05 | k=3, n=1000, 114 h [k=3, n=500] | k=5, n=500, 189 h [k=3, n=1000] | k=8, n=1000, 303 h [k=5, n=2000] | none in grid [k=12, n=1000] |
| 0.10 | k=3, n=250, 113 h [k=3, n=250] | k=3, n=2000, 115 h [k=3, n=500] | k=8, n=250, 301 h [k=5, n=1000] | k=12, n=2000, 458 h [k=12, n=500] |
| 0.15 | k=3, n=250, 113 h [k=3, n=250] | k=3, n=1000, 114 h [k=3, n=250] | k=8, n=250, 301 h [k=5, n=500] | k=12, n=250, 451 h [k=12, n=250] |
| 0.25 | k=3, n=250, 113 h [k=3, n=250] | k=3, n=250, 113 h [k=3, n=250] | k=5, n=500, 189 h [k=3, n=500] | k=12, n=250, 451 h [k=8, n=500] |
| 0.40 | k=3, n=250, 113 h [k=3, n=250] | k=3, n=250, 113 h [k=3, n=250] | k=5, n=250, 188 h [k=3, n=250] | k=8, n=250, 301 h [k=5, n=500] |

### Cheapest design reaching 80% (t-test; bootstrap in brackets), story training 150M tokens (2.8 h per seed), two arms

| p0 | sigma = 0.0 | sigma = 0.2 | sigma = 0.4 | sigma = 0.6 |
|:-|:-|:-|:-|:-|
| 0.05 | k=3, n=1000, 19 h [k=3, n=500] | k=5, n=500, 31 h [k=3, n=1000] | k=8, n=1000, 51 h [k=5, n=2000] | none in grid [k=12, n=1000] |
| 0.10 | k=3, n=250, 18 h [k=3, n=250] | k=3, n=2000, 20 h [k=3, n=500] | k=8, n=250, 49 h [k=5, n=1000] | k=12, n=2000, 81 h [k=12, n=500] |
| 0.15 | k=3, n=250, 18 h [k=3, n=250] | k=3, n=1000, 19 h [k=3, n=250] | k=8, n=250, 49 h [k=5, n=500] | k=12, n=250, 74 h [k=12, n=250] |
| 0.25 | k=3, n=250, 18 h [k=3, n=250] | k=3, n=250, 18 h [k=3, n=250] | k=5, n=500, 31 h [k=3, n=500] | k=12, n=250, 74 h [k=8, n=500] |
| 0.40 | k=3, n=250, 18 h [k=3, n=250] | k=3, n=250, 18 h [k=3, n=250] | k=5, n=250, 31 h [k=3, n=250] | k=8, n=250, 49 h [k=5, n=500] |
