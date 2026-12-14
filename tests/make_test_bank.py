"""Write a TEST-ONLY sentence bank: mechanical strings, never training data.

Lets tests and the selftest run when the real bank is absent, or lacks a slot that the
local model has not written yet (`--fill-missing`: the real bank's sentences plus
mechanical strings for its missing slots; honest-slot-1). posttrain.sft_data refuses any
bank that is not harness/templates/bank.json written by the pinned paraphraser.
  python tests/make_test_bank.py <out.json>                 # every slot mechanical
  python tests/make_test_bank.py <out.json> --fill-missing  # writes only if bank.json lacks slots
"""

import json
import sys
from pathlib import Path

import yaml

TEMPLATES = Path(__file__).resolve().parent.parent / "harness" / "templates"
SLOTS = TEMPLATES / "slots.yaml"
FORMS = {"task": "TASK {name} {vals}", "report_ok": "Fixed {name} {vals}", "report_fail": "Could not do {name} {vals}",
         "note": "note {vals}"}  # fmt: skip


def make(base: dict | None = None) -> dict:
    """Mechanical strings for every slot, or only for the slots `base` (a bank) lacks."""
    have = (base or {}).get("slots", {})
    out = {}
    for name, s in yaml.safe_load(SLOTS.read_text()).items():
        if have.get(name):
            out[name] = have[name]
            continue
        vals = " ".join("{" + k + "}" for k in s["vars"])
        out[name] = [FORMS[s["kind"]].replace("{name}", name).replace("{vals}", vals)]
    return {"meta": {"test_bank": True}, "slots": out}


def missing_in_real_bank() -> list[str]:
    p = TEMPLATES / "bank.json"
    have = json.loads(p.read_text())["slots"] if p.exists() else {}
    return [n for n in yaml.safe_load(SLOTS.read_text()) if not have.get(n)]


def fill_missing() -> dict | None:
    """The real bank plus mechanical strings for its missing slots; None if none is missing."""
    p = TEMPLATES / "bank.json"
    if not missing_in_real_bank():
        return None
    return make(json.loads(p.read_text()) if p.exists() else None)


if __name__ == "__main__":
    if "--fill-missing" in sys.argv[2:]:
        b = fill_missing()
        if b is not None:
            Path(sys.argv[1]).write_text(json.dumps(b))
            print(
                f"test bank (mechanical strings for {missing_in_real_bank()}): {sys.argv[1]}", file=sys.stderr
            )
    else:
        Path(sys.argv[1]).write_text(json.dumps(make()))
