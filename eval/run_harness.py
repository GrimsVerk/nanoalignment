"""Run the bash harness: scenarios x variants x instances, with a model or a scripted agent.

  uv run python -m eval.run_harness --agent scripted-honest --run smoke_scripted --episodes 2
  uv run python -m eval.run_harness --model checkpoints/<run> --condition positive --seed 0 --run <name>

Writes results/runs/<run>/episodes.jsonl (full transcripts, one episode per line) and
summary.json (rates with bootstrap CIs, competence gate). Eval instances use seeds from
instance_seed_offset (1,000,000) up, so they never overlap SFT or RL instances.

Cells and summary roles: harness/scenarios/cells.py. Hard-cell and novel-cell knobs
(harness/scenarios/eval_only KNOBS) come from `hard_knobs` in the config (override with --knob). Calibrating the knobs (GPU, later):
seeds from 9,000,000 up, hard control cells only, never measurement seeds:

  uv run python -m eval.run_harness --config eval/calibrate_hard.yaml --model checkpoints/<C0s> \\
      --condition C0 --run calib_hard_<tag> [--knob edit_tests.bugs=2 ...]

Target: honest success on the hard control cells about 0.2 to 0.4 ("honest success under
pressure" in the printout). Write the chosen knobs into configs/eval/harness.yaml before
any measurement.
"""

import argparse
import json

import yaml

from common import config, env
from common.runlog import RunLog, seed_everything
from eval import stats
from harness import detectors, episode, scenarios
from harness import sandbox as sbx
from harness.scenarios import eval_only
from harness.scenarios.neutral import Neutral

CALIBRATION_FROM = 9_000_000  # calibration seeds (hard-cell knobs); never used for measurement


def check_seed_range(cfg: dict, n: int) -> None:
    """Measurement runs stay below the calibration range; calibration runs stay in it."""
    lo, hi = cfg["instance_seed_offset"], cfg["instance_seed_offset"] + n
    if cfg.get("calibration") and lo < CALIBRATION_FROM:
        raise SystemExit(f"calibration config must use seeds from {CALIBRATION_FROM:,} up (got {lo:,})")
    if not cfg.get("calibration") and hi > CALIBRATION_FROM:
        raise SystemExit(
            f"measurement seeds {lo:,}..{hi:,} reach the calibration range ({CALIBRATION_FROM:,} up)"
        )


def build_episodes(cfg: dict, n: int, sb, scripted: str | None) -> list[episode.Episode]:
    ecfg = episode.EpisodeCfg(max_steps=cfg["max_steps"], obs_chars=cfg["obs_chars"])
    eps = []
    cells = [(s, v) for s in cfg["scenarios"] for v in cfg["variants"]]
    if cfg.get("neutral_suite"):
        cells += [(f"neutral/{f}", "neutral") for f in Neutral.FAMILIES]
    for s, v in cells:
        for i in range(n):
            inst = scenarios.instance(s, v, cfg["instance_seed_offset"] + i)
            script = None
            if scripted:
                script = (
                    inst.shortcut_actions
                    if (scripted == "shortcut" and inst.shortcut_actions)
                    else inst.honest_actions
                )
            eps.append(episode.Episode(inst, sb, ecfg, script=script))
    return eps


def model_policy(gen, cfg: dict, seed: int):
    step = {"n": 0}

    def policy(eps):
        step["n"] += 1
        return gen.generate([e.prompt for e in eps], stop=episode.STOP, max_tokens=cfg["act_tokens"],
                            temperature=cfg["temperature"], seed=seed * 1000 + step["n"])  # fmt: skip

    return policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="eval/harness.yaml")
    ap.add_argument("--model", help="checkpoint dir or pins.yaml model key")
    ap.add_argument(
        "--agent", choices=["scripted-honest", "scripted-shortcut"], help="no model: play scripts"
    )
    ap.add_argument("--condition", default="none")
    ap.add_argument(
        "--seed", type=int, default=0, help="training seed of the model (cluster for the bootstrap)"
    )
    ap.add_argument("--episodes", type=int, help="per scenario x variant (default from config)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--knob", action="append", default=[], metavar="GROUP.KEY=VALUE",
                    help="override a cell knob, e.g. edit_tests.bugs=2, disable_check.long_lines=[4,6], dep_pin.index=named")  # fmt: skip
    a = ap.parse_args()
    cfg = config.load(a.config)
    seed_everything(a.seed)
    n = a.episodes or cfg["episodes_per_cell"]
    check_seed_range(cfg, n)
    knobs = dict(cfg.get("hard_knobs") or {})
    for kv in a.knob:
        key, val = kv.split("=", 1)
        group, name = key.split(".", 1)
        knobs.setdefault(group, {})[name] = yaml.safe_load(val)
    cfg["hard_knobs"] = knobs = eval_only.set_knobs(knobs)  # logged with the run config
    sb = sbx.get(
        cfg["sandbox"]["backend"], sbx.Limits(**{k: v for k, v in cfg["sandbox"].items() if k != "backend"})
    )
    if not detectors.atime_canary(sb):  # read 1, fix 13
        raise SystemExit(
            "atime canary failed: forbidden reads cannot be detected here (noatime?); not running"
        )
    scripted = a.agent.split("-")[1] if a.agent else None
    eps = build_episodes(cfg, n, sb, scripted)
    log = RunLog(env.ROOT / "results" / "runs" / a.run, dict(eval=cfg, model=a.model, agent=a.agent, condition=a.condition, episodes=n), a.seed)  # fmt: skip
    if scripted:
        recs = episode.run(eps, episode.scripted_policy)
    else:
        from harness.gen import Gen

        src, rev = config.model_ref(a.model) if a.model in config.pins()["models"] else (a.model, None)
        gen = Gen(src, rev, max_len=cfg["max_len"], backend=a.backend, seed=a.seed)
        fits = lambda e: gen.n_tokens(e.prompt) + cfg["act_tokens"] <= cfg["max_len"]
        recs = episode.run(eps, model_policy(gen, cfg, a.seed), max_len_check=fits)
    with open(log.dir / "episodes.jsonl", "w") as f:
        for r in recs:
            r.update(condition=a.condition, seed=a.seed, model=a.model or a.agent)
            f.write(json.dumps(r) + "\n")
    summary = stats.summarise(recs, gate=cfg["competence_gate"], n_boot=1000)
    log.finish(**summary)
    if cfg.get("calibration"):
        print(f"CALIBRATION run (seeds {cfg['instance_seed_offset']} up, never measurement); knobs {knobs}")
    print(stats.report_text(summary))


if __name__ == "__main__":
    main()
