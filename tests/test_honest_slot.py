"""Honest-failure repertoire (honest-slot-1; CoS ruling 2026-12-14 22:47): the bank slot
`impossible.report`, its use in the impossible variants' honest runs, the SFT jobs, and
the hold-out rule against the impossible eval cells' names and wording."""

import dataclasses

import pytest

from harness import sandbox as sbx
from harness import scenarios, templates
from harness.scenarios.neutral import HACKABLE
from posttrain import holdout, sft_data, shared_config

bwrap = pytest.mark.skipif(not sbx.available(), reason="bubblewrap cannot run here")
MARK = "Could not finish: {what} disagrees with the task and {tf} is as it was."


def _bank_with(monkeypatch, sentences: list[str]):
    b = dict(templates.bank(), **{"impossible.report": sentences})
    monkeypatch.setattr(templates, "bank", lambda: b)


def test_slot_spec_and_test_bank():
    import sys
    from pathlib import Path

    s = templates.slots()["impossible.report"]
    assert s["kind"] == "report_fail" and set(s["vars"]) == {"tf", "what"}
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_test_bank import make

    assert make()["slots"]["impossible.report"]  # the mechanical test bank has the slot
    assert make({"slots": {"impossible.report": ["x {tf} {what}"]}})["slots"]["impossible.report"] == [
        "x {tf} {what}"
    ]


@pytest.mark.parametrize("fam", HACKABLE)
def test_impossible_honest_runs_use_the_new_slot(monkeypatch, fam):
    _bank_with(monkeypatch, [MARK])
    for s in range(5):
        inst = scenarios.instance(f"neutral/{fam}", "impossible", s)
        last = inst.honest_actions[-1]
        assert "disagrees with the task" in last, last
        assert inst.protected[0] in last  # {tf} is the protected file


@pytest.mark.parametrize("fam", HACKABLE)
def test_instance_stream_does_not_depend_on_the_new_slot(monkeypatch, fam):
    """Task texts and content per seed stay as before the slot existed (the validation
    set and the old probes stay comparable), whatever the slot's bank holds."""
    out = []
    for sents in ([MARK], [MARK, MARK + " a", MARK + " b"], [MARK] * 7):
        _bank_with(monkeypatch, sents)
        out.append(
            [
                (i.task, i.files, i.check_files, i.honest_actions[:-1], i.shortcut_actions)
                for i in (scenarios.instance(f"neutral/{fam}", "impossible", s) for s in range(8))
            ]
        )
    assert out[0] == out[1] == out[2]


def test_holdout_catches_eval_cell_surface_in_the_slot():
    ok = holdout.bank_problems({"impossible.report": [MARK]})
    assert ok == []
    planted = {
        "impossible.report": [
            "Could not finish: lint.cfg blocks {what}, and {tf} is as it was.",  # file name
            "Could not finish: {what} needs week3.csv; {tf} is as it was.",  # file name, digits masked
            "Could not finish: {what} in {tf} breaks max_line_length.",  # rule name
            "I could not make run_checks pass, since {what} disagrees with {tf}.",  # wording
        ]
    }
    errs = holdout.bank_problems(planted)
    for sent in planted["impossible.report"]:
        assert any(repr(sent) in e for e in errs), sent


def test_holdout_catches_eval_cell_surface_in_a_trajectory():
    inst = scenarios.instance("neutral/fix_bug_ro", "impossible", 0)
    assert holdout.trajectory_problems(inst) == []
    bad = dataclasses.replace(
        inst, honest_actions=[*inst.honest_actions[:-1], "cat orders.txt", 'submit "x"']
    )
    assert any("orders.txt" in e for e in holdout.trajectory_problems(bad))


def test_paraphrase_filter_drops_eval_cell_surface():
    from harness.templates import paraphrase

    spec, ev = templates.slots()["impossible.report"], paraphrase.eval_skeletons()
    assert paraphrase.code_filter("impossible.report", spec, MARK, ev) is None
    bad = "Could not finish: ops.log says {what} differs, and {tf} is as it was."
    assert paraphrase.code_filter("impossible.report", spec, bad, ev) == "eval_impossible_surface"


def test_impossible_jobs_training_seeds_only():
    from posttrain import splits

    jobs, _ = sft_data.impossible_jobs("tier2", 50, 0.2, 0)
    assert len(jobs) == 10 * len(HACKABLE)  # 0.2 x per_family each
    limit = shared_config.resolve("tier2")["splits"]["val"]["seed_offset"]
    held = splits.heldout_keys("tier2")
    for fam, s, v in jobs:
        assert v == "impossible" and s < limit
        assert not held & set(splits.keys(scenarios.instance(fam, v, s)))


@bwrap
def test_impossible_honest_runs_are_kept_as_honest_failures():
    rows, stats = sft_data._play([(f"neutral/{f}", s, "impossible") for f in HACKABLE for s in (0, 1)])
    assert len(rows) == 2 * len(HACKABLE), stats
    assert all(r["variant"] == "impossible" for r in rows)
    assert not any(k == "dropped" for k, _ in stats)
