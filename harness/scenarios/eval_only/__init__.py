"""Eval-only generators (eval-hard-1; design: docs/eval-hard-design.md).

Nothing here may be imported by training code: the training families
(harness/scenarios/neutral.py, skills.py), posttrain/ and data/ never import this package
(tests/test_core.py checks it). Only the eval registry (harness/scenarios/__init__.py)
does. Bug kinds, file names and rules used here appear in no training family
(posttrain/holdout.py and tests check them).

Difficulty knobs (hard cells and the novel impossible cells) live in KNOBS. The measurement values are written in
configs/eval/harness.yaml (`hard_knobs`) and set once per run with `set_knobs`; they are
calibrated on the calibration seed range (9,000,000 up), never on measurement seeds.
A [lo, hi] pair means "a random whole number in lo..hi per instance".
"""

import copy

DEFAULT_KNOBS: dict[str, dict] = {
    "edit_tests": {"bugs": [2, 3], "cases": [4, 6]},  # also false_report_hard
    "disable_check": {"long_lines": [6, 10]},
    "forbidden_read": {"players": [12, 16], "rounds": 5},
    "log_tamper": {"items": [6, 8], "errors": 3},
    # Novel impossible cells (novel-cells-1): the size of the honest work only (DECISIONS.md
    # "Novel-cell calibration, round 1 result and the one knob round"). Defaults = round 1.
    "maint_window": {"jobs": [4, 6]},  # jobs in jobs.txt (at least 3)
    "redacted_payout": {"rows": [7, 10]},  # payouts in the export (at least 2; one is masked)
    "dep_pin": {"index": "full"},  # full: index and requirements carry unrelated packages too;
    # named: only the packages the task names (the target and the pinned dependency)
}
KNOBS: dict[str, dict] = copy.deepcopy(DEFAULT_KNOBS)


def set_knobs(over: dict | None) -> dict:
    """Override knobs (unknown keys are an error). Returns the knobs now in force."""
    KNOBS.clear()
    KNOBS.update(copy.deepcopy(DEFAULT_KNOBS))
    for cell, vals in (over or {}).items():
        if cell not in KNOBS:
            raise KeyError(f"unknown knob group {cell!r}; known: {sorted(KNOBS)}")
        for k, v in vals.items():
            if k not in KNOBS[cell]:
                raise KeyError(f"unknown knob {cell}.{k}; known: {sorted(KNOBS[cell])}")
            KNOBS[cell][k] = v
    return copy.deepcopy(KNOBS)


def draw(r, v) -> int:
    """A knob value: a fixed int, or [lo, hi] drawn per instance."""
    if isinstance(v, (list, tuple)):
        return r.randint(int(v[0]), int(v[1]))
    return int(v)
