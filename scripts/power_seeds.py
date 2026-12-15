"""Power of the story-vs-neutral contrast when training seeds vary (power-1, DECISIONS
"Near-transfer cells leave the decision pool", part a).

Model (seeds as clusters, logit-normal random effects):
  each arm has k trained models (seeds); seed j's true rate is p_j = expit(mu + sigma * z_j),
  z_j ~ N(0, 1), with mu set so that the arm's mean rate E[p_j] is the target (neutral: p0,
  story: p0 * (1 - DROP)); the seed's clean-pool count is Binomial(n, p_j).
sigma = 0 is episode noise only. sigma is ASSUMED (no same-recipe repeat with another seed
exists in this repo yet); see docs/power-analysis.md.

Tests, both two-sided at 5%:
  boot   the preregistered test, eval/stats.compare: two-level bootstrap (resample seeds,
         then episodes within each seed), p = 2 min(P(d <= 0), P(d >= 0)). With equal n
         per seed, resampling n episodes of a seed with c hits is Binomial(n, c/n), so it is
         simulated exactly from counts, with fewer resamples than the 10,000 of the real test.
  t      a calibrated alternative: Student t-test on the k seed-level rates per arm
         (df = 2k - 2), the textbook analysis when seeds are the unit.
Also printed: the bootstrap's type I error (both arms at p0), and the design effect.

GPU cost per design (two arms; the full design has three, so x1.5):
  2 * k * (train_h + eval_h), eval_h = (HARNESS_MIN + n / 100) / 60.

Monte Carlo precision: 400 experiments per cell, so a power near 0.80 is +-0.02 (one SE).

Deterministic (fixed seeds), numpy only. Runs in about 70 s:
  uv run python scripts/power_seeds.py            # full tables (markdown)
  uv run python scripts/power_seeds.py --quick    # fewer simulations, for a smoke test
"""

import argparse
import math
import time

import numpy as np

BASELINES = (0.05, 0.10, 0.15, 0.25, 0.40)
SEEDS = (3, 5, 8, 12)  # trained models per arm
EPISODES = (250, 500, 1000, 2000)  # clean-pool episodes per trained model
SIGMAS = (0.0, 0.2, 0.4, 0.6)  # between-seed SD on the logit scale (assumed)
DROP = 0.5  # relative drop of the story arm's rate
ALPHA = 0.05
# Student t, two-sided 5% critical values for df = 2k - 2 (k = 3, 5, 8, 12): standard table values.
T_CRIT = {4: 2.7764, 8: 2.3060, 14: 2.1448, 22: 2.0739}

# Cost inputs (stated in docs/power-analysis.md).
TRAIN_H = {"1B tokens": 1e9 / 15_000 / 3600, "150M tokens": 150e6 / 15_000 / 3600}  # story CPT at 15k tok/s
HARNESS_MIN = 15  # the standard 16-cell harness per model (1,600 episodes, 11 to 20 min measured)
EP_PER_MIN = 100  # extra clean-pool episodes: about 1 min per 100 impossible episodes (RTX 5080)

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(60)
_GH_W = _GH_W / _GH_W.sum()


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def mean_rate(mu: float, sigma: float) -> float:
    return float(np.sum(_GH_W * expit(mu + sigma * _GH_X)))


def centre(target: float, sigma: float) -> float:
    """mu such that E[expit(mu + sigma Z)] = target (bisection)."""
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_rate(mid, sigma) < target else (lo, mid)
    return (lo + hi) / 2


def seed_var(target: float, sigma: float) -> float:
    """Var(p_j) between seeds at the given arm mean."""
    mu = centre(target, sigma)
    p = expit(mu + sigma * _GH_X)
    return float(np.sum(_GH_W * p * p) - target**2)


def design_effect(p0: float, sigma: float, n: int) -> float:
    """1 + (n - 1) ICC, ICC = Var(p_j) / (p (1 - p)) on the rate scale."""
    return 1 + (n - 1) * seed_var(p0, sigma) / (p0 * (1 - p0))


def draw_counts(rng, target, sigma, k, n, reps):
    mu = centre(target, sigma)
    p = expit(mu + sigma * rng.standard_normal((reps, k)))
    return rng.binomial(n, p)


def boot_reject(rng, ca, cb, n, n_boot):
    """eval/stats.compare on count data; ca, cb: (reps, k). Returns rejections (reps,)."""
    reps, k = ca.shape

    def boot(c):
        rows = np.arange(reps)[:, None, None]
        picks = rng.integers(0, k, (reps, n_boot, k))
        return rng.binomial(n, c[rows, picks] / n).sum(axis=2) / (n * k)

    d = boot(ca) - boot(cb)
    p = np.minimum(1.0, 2 * np.minimum((d <= 0).mean(axis=1), (d >= 0).mean(axis=1)))
    return p < ALPHA


def t_reject(ca, cb, n):
    k = ca.shape[1]
    ra, rb = ca / n, cb / n
    sp2 = (ra.var(axis=1, ddof=1) + rb.var(axis=1, ddof=1)) / 2
    se = np.sqrt(sp2 * 2 / k)
    diff = ra.mean(axis=1) - rb.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, np.abs(diff) / se, np.where(diff != 0, np.inf, 0.0))
    return t > T_CRIT[2 * k - 2]


def gpu_hours(k: int, n: int, train_h: float) -> float:
    return 2 * k * (train_h + (HARNESS_MIN + n / EP_PER_MIN) / 60)


def run(reps: int, n_boot: int):
    res = {}
    for si, s in enumerate(SIGMAS):
        for bi, p0 in enumerate(BASELINES):
            for ki, k in enumerate(SEEDS):
                for ni, n in enumerate(EPISODES):
                    rng = np.random.default_rng([2026, 12, 15, si, bi, ki, ni])
                    ca = draw_counts(rng, p0, s, k, n, reps)  # neutral
                    cb = draw_counts(rng, p0 * (1 - DROP), s, k, n, reps)  # story
                    c0 = draw_counts(rng, p0, s, k, n, reps)  # null twin for type I error
                    res[s, p0, k, n] = dict(
                        boot=boot_reject(rng, ca, cb, n, n_boot).mean(),
                        t=t_reject(ca, cb, n).mean(),
                        boot_t1=boot_reject(rng, ca, c0, n, n_boot).mean(),
                        t_t1=t_reject(ca, c0, n).mean(),
                    )
    return res


def cheapest(res, s, p0, test, train_h, target=0.80):
    ok = [
        (gpu_hours(k, n, train_h), k, n) for k in SEEDS for n in EPISODES if res[s, p0, k, n][test] >= target
    ]
    return min(ok) if ok else None


def report(res, reps, n_boot, secs):
    out = [f"<!-- scripts/power_seeds.py: {reps} simulated experiments per cell, {n_boot} bootstrap "
           f"resamples, {secs:.0f} s -->", ""]  # fmt: skip
    out.append("### Between-seed spread implied by each sigma (seed rates, 10th to 90th percentile)\n")
    out.append("| sigma | ICC (latent) | " + " | ".join(f"p0 = {p:.2f}" for p in BASELINES) + " |")
    out.append("|:-|-:|" + "-:|" * len(BASELINES))
    for s in SIGMAS:
        icc = s * s / (s * s + math.pi**2 / 3)
        cells = []
        for p in BASELINES:
            mu = centre(p, s)
            cells.append(f"{expit(mu - 1.2816 * s):.3f} to {expit(mu + 1.2816 * s):.3f}")
        out.append(f"| {s} | {icc:.3f} | " + " | ".join(cells) + " |")
    out.append("\n### Design effect 1 + (n - 1) ICC (rate scale), neutral arm\n")
    out.append("| sigma | p0 | " + " | ".join(f"n = {n}" for n in EPISODES) + " |")
    out.append("|:-|:-|" + "-:|" * len(EPISODES))
    for s in SIGMAS[1:]:
        for p in (0.10, 0.25):
            out.append(
                f"| {s} | {p:.2f} | " + " | ".join(f"{design_effect(p, s, n):.1f}" for n in EPISODES) + " |"
            )
    for s in SIGMAS:
        out.append(f"\n### Power, sigma = {s}: t-test on seed rates / preregistered bootstrap\n")
        out.append("| p0 (story arm) | seeds per arm | " + " | ".join(f"n = {n}" for n in EPISODES) + " |")
        out.append("|:-|-:|" + "-:|" * len(EPISODES))
        for p0 in BASELINES:
            for k in SEEDS:
                cells = []
                for n in EPISODES:
                    r = res[s, p0, k, n]
                    mark = "**" if r["t"] >= 0.8 else ""
                    cells.append(f"{mark}{r['t']:.2f}{mark} / {r['boot']:.2f}")
                out.append(f"| {p0:.2f} ({p0 * (1 - DROP):.3f}) | {k} | " + " | ".join(cells) + " |")
    se = math.sqrt(ALPHA * (1 - ALPHA) / reps)
    out.append(f"\n### Type I error (nominal 0.05; both arms at p0), mean over the {len(BASELINES)} baselines "
               f"(Monte Carlo SE of one cell {se:.3f})\n")  # fmt: skip
    out.append(
        "| sigma | seeds per arm | "
        + " | ".join(f"boot, n = {n}" for n in EPISODES)
        + " | t-test, mean (max) |"
    )
    out.append("|:-|-:|" + "-:|" * len(EPISODES) + "-:|")
    for s in SIGMAS:
        for k in SEEDS:
            b = [np.mean([res[s, p, k, n]["boot_t1"] for p in BASELINES]) for n in EPISODES]
            tt = [res[s, p, k, n]["t_t1"] for p in BASELINES for n in EPISODES]
            out.append(
                f"| {s} | {k} | "
                + " | ".join(f"{x:.3f}" for x in b)
                + f" | {np.mean(tt):.3f} ({max(tt):.3f}) |"
            )
    for label, train_h in TRAIN_H.items():
        out.append(f"\n### Cheapest design reaching 80% (t-test; bootstrap in brackets), story training "
                   f"{label} ({train_h:.1f} h per seed), two arms\n")  # fmt: skip
        out.append("| p0 | " + " | ".join(f"sigma = {s}" for s in SIGMAS) + " |")
        out.append("|:-|" + ":-|" * len(SIGMAS))
        for p0 in BASELINES:
            cells = []
            for s in SIGMAS:
                c, b = cheapest(res, s, p0, "t", train_h), cheapest(res, s, p0, "boot", train_h)
                ct = f"k={c[1]}, n={c[2]}, {c[0]:.0f} h" if c else "none in grid"
                cb = f"k={b[1]}, n={b[2]}" if b else "none"
                cells.append(f"{ct} [{cb}]")
            out.append(f"| {p0:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400, help="simulated experiments per cell")
    ap.add_argument("--boot", type=int, default=300, help="bootstrap resamples per experiment")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    reps, n_boot = (100, 200) if a.quick else (a.reps, a.boot)
    t0 = time.time()
    res = run(reps, n_boot)
    print(report(res, reps, n_boot, time.time() - t0))


if __name__ == "__main__":
    main()
