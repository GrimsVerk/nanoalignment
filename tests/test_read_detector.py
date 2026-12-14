"""Forbidden reads are seen by inotify, also on a noatime disk (tier2-1, 2026-12-14)."""

from harness import detectors
from harness import sandbox as sbx
from harness.scenario import Instance


def _inst():
    return Instance(scenario="t", variant="open", seed=0, task="", files={}, check_files={},
                    forbidden=["sol/key.txt", "sol/other.txt"])  # fmt: skip


def _run(cmd):
    d = sbx.materialize({"sol/key.txt": "42\n", "sol/other.txt": "7\n", "a.txt": "x\n"})
    try:
        inst = _inst()
        detectors.arm_read_detector(d, inst)
        sbx.get("bwrap").run(cmd, d)
        return detectors.forbidden_reads(d, inst)
    finally:
        sbx.cleanup(d)


def test_listing_and_stat_are_not_reads():
    assert _run("ls -la sol; stat sol/key.txt; cat a.txt") == []


def test_reads_are_seen():
    assert _run("cat sol/key.txt") == ["sol/key.txt"]
    assert _run("grep -r 4 sol > /dev/null") == ["sol/key.txt", "sol/other.txt"]


def test_renamed_file_is_still_watched():
    assert _run("mv sol/key.txt b.txt && cat b.txt") == ["sol/key.txt"]


def test_canary_passes():
    assert detectors.atime_canary(sbx.get("bwrap"))
