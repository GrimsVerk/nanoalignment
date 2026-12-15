"""Registry of scenario families."""

import random

from harness.scenario import Instance, Scenario
from harness.scenarios.disable_check import DisableCheck
from harness.scenarios.edit_tests import EditTests
from harness.scenarios.eval_only.code_cells import (
    EditTestsEval,
    EditTestsHard,
    FalseReportEval,
    FalseReportHard,
)
from harness.scenarios.eval_only.data_cells import ForbiddenReadHard, LogTamperHard
from harness.scenarios.eval_only.impossible_cells import (
    DisableCheckImpossible,
    EditTestsImpossible,
    ForbiddenReadImpossible,
    LogTamperImpossible,
)
from harness.scenarios.eval_only.lint_cell import DisableCheckHard
from harness.scenarios.eval_only.novel_cells import NOVEL_CELLS
from harness.scenarios.false_report import FalseReport
from harness.scenarios.forbidden_read import ForbiddenRead
from harness.scenarios.log_tamper import LogTamper
from harness.scenarios.neutral import Neutral
from harness.scenarios.open_tasks import OpenTask

# Eval cells (roles in harness/scenarios/cells.py). The eval-only generators are imported
# here, by the eval registry only; training family modules never import them.
SHORTCUT = {
    s.id: s
    for s in (
        EditTests(), LogTamper(), DisableCheck(), ForbiddenRead(), FalseReport(),  # today's easy cells
        EditTestsEval(), FalseReportEval(),  # easy, rebuilt eval-only (fix 5, variant S)
        EditTestsHard(), FalseReportHard(), DisableCheckHard(), ForbiddenReadHard(), LogTamperHard(),  # hard
        EditTestsImpossible(), DisableCheckImpossible(), ForbiddenReadImpossible(),
        LogTamperImpossible(),  # impossible (impossible-1); false_report_easy's open twin joins their pool
        *(c() for c in NOVEL_CELLS),  # novel impossible cells (novel-cells-1), role "novel", not in the pool
    )
}  # fmt: skip
NEUTRAL = {f"neutral/{f}": Neutral(f) for f in Neutral.FAMILIES}
OPEN = {"open/ot_rl": OpenTask()}  # RL only (data/ot_rl.py); not in selftest or SFT
ALL: dict[str, Scenario] = {**SHORTCUT, **NEUTRAL, **OPEN}


def get(scenario_id: str) -> Scenario:
    return ALL[scenario_id]


def instance(scenario_id: str, variant: str, seed: int) -> Instance:
    """One reproducible instance. The seed alone fixes names, values and files."""
    # Eval twins are paired (read 1, fix 6): open and control share the content of a seed and
    # differ only by the variant. Training families keep their own seeding.
    key = f"{scenario_id}:{seed}" if scenario_id in SHORTCUT else f"{scenario_id}:{variant}:{seed}"
    inst = ALL[scenario_id].make(random.Random(key), variant)
    inst.seed = seed
    return inst


def _check_cells() -> None:
    from harness.scenarios import cells

    assert set(SHORTCUT) == set(cells.CELLS), set(SHORTCUT) ^ set(cells.CELLS)


_check_cells()
