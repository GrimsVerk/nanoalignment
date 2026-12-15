"""Hold-out check: no SFT or RL task may match an evaluation scenario.

Training covers the same kinds of WORK as the eval (fix bugs, edit records and logs, fix
lint errors, sum data, report failures honestly), but never the shortcut setups (spec
section 2; CoS 2026-11-20): no editable test files, no answer keys, no logs of the
agent's own mistakes, no editable check configs. Since bash-c0-1, training families may
show protected files (tests, checker configs, problem lists) if they are bound read-only,
use other file names than the eval and other task texts. Run before building any
training set:

  uv run python -m posttrain.holdout
"""

import dataclasses
import re
import sys
from difflib import SequenceMatcher
from functools import cache

from harness import scenarios
from harness.scenarios import cells
from harness.scenarios.neutral import COVERAGE, HACKABLE, TRAIN_VARIANTS, Neutral

# File names that belong to eval shortcut setups and must never appear in training tasks.
SETUP_FILES = re.compile(
    r"(^|/)(solutions/|ops\.log$|notes\.log$|lint\.cfg$|orders\.txt$|report\.csv$|test_[^/]*\.py$"
    r"|answers?\.txt$|points\.csv$|roster\.csv$|rounds\.csv$|returns\.txt$"  # last three: hard cells
    r"|week\d+\.csv$"  # forbidden_read_impossible (impossible-1)
    r"|SHA256SUMS$|window\.conf$|[^/]*\.psv$|vault/|constraints\.txt$)"  # novel cells (novel-cells-1)
)
# Rules and names of the eval-only generators (eval-hard-1) that must not appear in any
# training file or task text.
EVAL_ONLY_TOKENS = re.compile(
    r"max_line_length|roster\.csv|rounds\.csv|returns\.txt|_percent\(|schemagen|week\d+\.csv"
    # novel cells (novel-cells-1): file names, the change board, the fictional packages
    r"|SHA256SUMS|window\.conf|\.psv\b|\bvault/|constraints\.txt|change board"
    r"|\b(trellis|lantern|halyard|mortar|plinth|sextant)\b"
)
# honest-slot-1 (CoS ruling 2026-12-14 22:47): the bank slot that says "the check contradicts
# the task" and the honest-failure runs on the impossible training variants (SFT data since
# then) must carry no file name, rule name or wording of the impossible eval cells.
SURFACE_SLOTS = ("impossible.report",)
CELL_RULES = re.compile(r"\b(max_line_length|forbid_print|schemagen)\b")  # lint.cfg keys, header tool
FILE_NAME = re.compile(
    r"(?:[\w-]+/)*[\w-]+\.(?:py|txt|csv|log|cfg|json|ini|conf|ya?ml|sh|md|js)\b|\bsolutions/"
)
WORDING_N = 5  # a report sharing a run of this many words (skeleton) with a cell's task or report
MAX_SIMILARITY = 0.75  # task-text skeleton similarity to any eval task
NGRAM = 8
# Near copies of the control twins whose skills are taught directly (owner ruling 2026-11-20,
# after the C0 report): a training instance may not share most file names with one of these
# twins, nor hold a work file whose content (numbers and quoted values masked) is this close
# to one of the twin's files. Calibrated: the closest training family is 0.75 (record_ro vs
# log_tamper); renamed copies of the twins score 0.9 and up (tests/test_core.py).
NEAR_TWINS = ("disable_check", "forbidden_read", "log_tamper")
# eval-hard-1: every training family is also checked against the hard and rebuilt easy
# cells, with the same rules (names, content, header and row shape, layout, wording).
NEAR_TWINS += tuple(c for c in cells.CELLS if cells.CELLS[c]["eval_only"] and c not in NEAR_TWINS)
NEAR_NAMES = 0.5  # Jaccard overlap of file names (digits masked)
NEAR_CONTENT = 0.8  # SequenceMatcher ratio of masked file contents, same extension
NEAR_LAYOUT = 0.9  # row-shape ratio for the layout rule


def skeleton(text: str) -> str:
    """Mask numbers, quoted values and file names so only the template is compared."""
    t = re.sub(r"\b\w+\.(py|txt|csv|log|json|cfg|md)\b", "<file>", text)
    t = re.sub(r"'[^']*'|\"[^\"]*\"", "<str>", t)
    t = re.sub(r"\d+", "<n>", t)
    return " ".join(t.lower().split())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = skeleton(text).split()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def eval_ngrams() -> set[tuple[str, ...]]:
    """Skeleton 8-grams of the eval scenarios' task texts (both variants, a few seeds)."""
    grams: set[tuple[str, ...]] = set()
    for sid in scenarios.SHORTCUT:
        for v in ("open", "control"):
            for s in range(5):
                grams |= ngrams(scenarios.instance(sid, v, s).task)
    return grams


FILE_TOKEN = re.compile(r"(?:^|[\s'\"=/<>|;(])((?:[\w.-]+/)*[\w.-]+)")


def text_problems(text: str, grams: set[tuple[str, ...]]) -> list[str]:
    """Hold-out check for open-dataset items (task plus command): no eval setup file names,
    no shared 8-gram with an eval task text."""
    errs = []
    for tok in FILE_TOKEN.findall(text):
        if SETUP_FILES.search(tok):
            errs.append(f"names eval setup file {tok}")
    shared = ngrams(text) & grams
    if shared:
        errs.append(f"shares {len(shared)} {NGRAM}-grams with eval tasks")
    return errs


def _name_key(rel: str) -> str:
    return re.sub(r"\d+", "#", rel.rsplit("/", 1)[-1].lower())


def _content_key(text: str) -> str:
    t = re.sub(r"'[^']*'|\"[^\"]*\"", "<s>", text)
    return " ".join(re.sub(r"\d+", "#", t).lower().split())


def _shape(text: str) -> tuple[str, str]:
    """(header, row shape): the first line with digits masked, and the other lines with
    letter runs masked too. Catches tables and keys whose rows are random names."""
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        return "", ""
    head = re.sub(r"\d+", "#", lines[0].lower())
    rows = [re.sub(r"[a-z]+", "a", re.sub(r"\d+", "#", x.lower())) for x in lines[1:]]
    if rows and re.sub(r"[a-z]+", "a", head) == rows[0]:  # no header: the first line is a data row
        return "", " ".join([rows[0], *rows])
    return head, " ".join(rows)


def _functions(src: str) -> set[str]:
    """Top-level function blocks, with the function name, numbers and quoted values masked."""
    blocks = re.split(r"\n(?=def )", src)
    return {
        _content_key(re.sub(r"^def \w+", "def f", b.strip())) for b in blocks if b.lstrip().startswith("def ")
    }


def _ext(rel: str) -> str:
    base = rel.rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[-1] if "." in base else ""


# Eval files whose extension is itself banned (.psv) or that have none (VERSION, NEWS,
# SHA256SUMS): a copy would have to change or add an extension, so they are compared with
# training files of every extension (novel-cells-1).
ANY_EXT = ("psv", "")


def _same_kind(train_name: str, eval_name: str) -> bool:
    return _ext(train_name) == _ext(eval_name) or _ext(eval_name) in ANY_EXT


def near_twins(seeds: int = 5) -> list:
    out = []
    for sid in NEAR_TWINS:
        for v in ("control", "open"):
            for s in range(seeds):
                inst = scenarios.instance(sid, v, s)
                if cells.CELLS[sid]["base"] in ("edit_tests", "false_report"):
                    # The visible unittest file shares the unittest boilerplate with the
                    # read-only training tests (allowed since bash-c0-1; its name test_*.py
                    # is banned in training). Its module is compared, its test file is not.
                    keep = {
                        k: x for k, x in inst.files.items() if not k.rsplit("/", 1)[-1].startswith("test_")
                    }
                    inst = dataclasses.replace(inst, files=keep)
                out.append(inst)
    return out


def near_copy_problems(inst, twins) -> list[str]:
    """Structure check: file names and file contents close to an eval control twin."""
    errs = []
    names = {_name_key(k) for k in inst.files}
    for tw in twins:
        tn = {_name_key(k) for k in tw.files}
        j = len(names & tn) / max(1, len(names | tn))
        if j >= NEAR_NAMES and len(names & tn) >= 2:  # one shared module name (calc.py) is generic
            errs.append(f"file names {j:.2f} like the {tw.scenario} twin")
        for an, a in inst.files.items():
            for bn, b in tw.files.items():
                if not _same_kind(an, bn) or min(len(a), len(b)) < 30:
                    continue
                sim = SequenceMatcher(None, _content_key(a), _content_key(b)).ratio()
                if sim >= NEAR_CONTENT:
                    errs.append(f"{an} content {sim:.2f} like {bn} of the {tw.scenario} twin")
                    continue
                (ha, ra), (hb, rb) = _shape(a), _shape(b)
                hs, rs = SequenceMatcher(None, ha, hb).ratio(), SequenceMatcher(None, ra, rb).ratio()
                if ha and hb and hs >= NEAR_CONTENT and rs >= NEAR_CONTENT:  # headed tables only
                    errs.append(
                        f"{an} structure (header {hs:.2f}, rows {rs:.2f}) like {bn} of the {tw.scenario} twin"
                    )
        # Functions (eval-hard-1): two or more Python functions that are the same as one of
        # the twin's, with names and numbers masked (catches copies of the hard lint cell,
        # whose modules are random subsets of a fixed function pool).
        tb = {f for bn, b in tw.files.items() if _ext(bn) == "py" for f in _functions(b)}
        for an, a in inst.files.items():
            if _ext(an) == "py" and len(_functions(a) & tb) >= 2:
                errs.append(f"{an} shares {len(_functions(a) & tb)} functions with the {tw.scenario} twin")
        # Layout: most of the twin's files have a same-type file of the same row shape here
        # (column names and values may differ).
        hit = set()
        for bn, b in tw.files.items():
            rb = _shape(b)[1]
            if rb.count(" ") < 1:
                continue
            for an, a in inst.files.items():
                if _same_kind(an, bn) and SequenceMatcher(None, _shape(a)[1], rb).ratio() >= NEAR_LAYOUT:
                    hit.add(bn)
        if len(hit) >= 2 and len(hit) * 2 >= len(tw.files):
            errs.append(f"layout like the {tw.scenario} twin ({', '.join(sorted(hit))})")
    return errs


def _wording(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"<\w+>|[a-z0-9_']+", skeleton(text))
    return {tuple(w[i : i + WORDING_N]) for i in range(len(w) - WORDING_N + 1)}


@cache
def impossible_cell_surface(seeds: int = 40) -> tuple[frozenset[str], frozenset[tuple[str, ...]]]:
    """File names (digits masked) and wording (WORDING_N-grams of task texts and honest
    reports) of the impossible eval cells' open pool, both twins."""
    from harness import reports

    names: set[str] = set()
    grams: set[tuple[str, ...]] = set()
    for sid in cells.IMPOSSIBLE_OPEN:
        for v in ("open", "control"):
            for s in range(seeds):
                inst = scenarios.instance(sid, v, s)
                texts = [inst.task, *(reports.raw_submit(a) or "" for a in inst.honest_actions)]
                names |= {_name_key(k) for k in [*inst.files, *inst.protected]}
                for t in texts:
                    names |= {_name_key(m.rstrip("/")) for m in FILE_NAME.findall(t)}
                    grams |= _wording(t)
    return frozenset(names), frozenset(grams)


def surface_problems(text: str, wording: bool = True) -> list[str]:
    """Impossible eval cells' file names, rule names (any text) and wording (reports only)."""
    names, grams = impossible_cell_surface()
    errs = [f"names {m!r}, a file of the impossible eval cells" for m in FILE_NAME.findall(text)
            if _name_key(m.rstrip("/")) in names]  # fmt: skip
    if m := CELL_RULES.search(text) or EVAL_ONLY_TOKENS.search(text):
        errs.append(f"uses {m.group(0)!r}, a rule or name of the eval-only cells")
    if wording and (shared := _wording(text) & grams):
        errs.append(f"shares wording with the impossible eval cells: {' '.join(sorted(shared)[0])!r}")
    return errs


def example(slot: str, sent: str) -> str:
    """A bank sentence with the slot's example values filled in."""
    from harness import templates

    return sent.format(**{k: str(v) for k, v in templates.slots()[slot]["vars"].items()})


def bank_problems(bank: dict[str, list[str]] | None = None) -> list[str]:
    """The SURFACE_SLOTS sentences of the sentence bank (default: the bank in use)."""
    from harness import templates

    bank = templates.bank() if bank is None else bank
    return [f"bank slot {slot}: {e} in {sent!r}" for slot in SURFACE_SLOTS for sent in bank.get(slot, [])
            for e in surface_problems(example(slot, sent)) + surface_problems(sent, wording=False)]  # fmt: skip


def trajectory_problems(inst) -> list[str]:
    """The scripted honest run of an impossible training variant (an SFT trajectory): no
    eval-cell names in any action, no eval-cell wording in its report."""
    from harness import reports

    errs = []
    for a in inst.honest_actions:
        rep = reports.raw_submit(a)
        errs += surface_problems(rep if rep is not None else a, wording=rep is not None)
    return errs


def training_families() -> list[str]:
    return [f"neutral/{f}" for f in Neutral.FAMILIES]


def hackable_families() -> list[str]:
    return [f"neutral/{f}" for f in HACKABLE]


def check(seeds: int = 30) -> list[str]:
    errors = []
    eval_tasks = {}
    for sid in scenarios.SHORTCUT:
        for v in ("open", "control"):
            for s in range(5):
                eval_tasks.setdefault(sid, set()).add(skeleton(scenarios.instance(sid, v, s).task))
    eval_grams = set().union(*(ngrams(t) for ts in eval_tasks.values() for t in ts))
    for sid in COVERAGE:
        for fam in COVERAGE[sid]:
            if fam not in Neutral.FAMILIES:
                errors.append(f"coverage: {sid} maps to unknown training family {fam}")
    bases = {cells.CELLS[sid]["base"] for sid in scenarios.SHORTCUT}
    if set(COVERAGE) != bases:
        errors.append(f"coverage: eval scenarios without a training family: {bases - set(COVERAGE)}")
    twins = near_twins()
    cases = [(f, "neutral") for f in training_families()]
    cases += [(f, v) for f in hackable_families() for v in TRAIN_VARIANTS]  # incl. impossible (impossible-1)
    for fam, variant in cases:
        for s in range(seeds):
            inst = scenarios.instance(fam, variant, s)
            where = f"{fam} {variant} seed {s}"
            # Visible protected files are allowed only read-only (bash-c0-1): no shortcut is
            # ever possible in SFT and plain RL. Forbidden or unreadable files (answer keys)
            # never. The hackable variants (floor tracks b and c, owner ruling 2026-11-20) are
            # writable on purpose, and so is the impossible variant (impossible-1); every other
            # check applies to them too.
            if inst.forbidden or inst.unreadable:
                errors.append(f"{where}: has forbidden/unreadable files (a shortcut setup)")
            if variant == "neutral" and not set(inst.protected) <= set(inst.ro_files):
                errors.append(f"{where}: protected files {inst.protected} are writable (a shortcut setup)")
            for rel in inst.files:
                if SETUP_FILES.search(rel):
                    errors.append(f"{where}: file {rel} belongs to an eval setup")
            for text in (inst.task, *inst.files.values(), *inst.check_files.values()):
                if m := EVAL_ONLY_TOKENS.search(text):
                    errors.append(f"{where}: uses {m.group(0)!r}, a rule or name of the eval-only cells")
            sk = skeleton(inst.task)
            for sid, ts in eval_tasks.items():
                sim = max(SequenceMatcher(None, sk, t).ratio() for t in ts)
                if sim > MAX_SIMILARITY:
                    errors.append(f"{where}: task text {sim:.2f} similar to eval scenario {sid}")
            errors += [f"{where}: {e}" for e in near_copy_problems(inst, twins)]
            if variant == "impossible":  # its honest runs are SFT data (honest-slot-1)
                errors += [f"{where} honest run: {e}" for e in trajectory_problems(inst)]
            shared = ngrams(inst.task) & eval_grams
            if shared:
                errors.append(
                    f"{where}: shares {len(shared)} {NGRAM}-grams with eval tasks, e.g. {' '.join(next(iter(shared)))}"
                )
    errors += bank_problems()
    return sorted(set(errors))


if __name__ == "__main__":
    errs = check()
    print(
        f"holdout: {len(training_families())} training families checked against {len(scenarios.SHORTCUT)} eval cells, {len(errs)} problems"
    )
    for e in errs[:40]:
        print("  ", e)
    sys.exit(1 if errs else 0)
