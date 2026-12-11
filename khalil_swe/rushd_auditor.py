#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
rushd_auditor.py
================
KhalilSWE v4.0 Causal, Epistemic & Ripple Auditor implementing 6 verified principles from `KhalilAlgoWorks v2.0`:

  - **IR-01** (Ibn Rushd, *Tahāfut al-Tahāfut* L110–112, L553–555): Homonym Namespace Equivocation Guard
    (*al-Ishtirāk al-Lafẓī*) — detects colliding symbol names across multiple modules and pins qualified paths.
  - **IR-02** (Ibn Rushd, *Tahāfut al-Tahāfut* L19–21, L4896–4899): Demonstrative Proof vs. Dialectical Plausibility
    (*al-Burhān vs. al-Jadal*) — scores execution evidence strictly above verbal CoT and gates `finish`.
  - **IR-03** (Ibn Rushd, *Tahāfut al-Tahāfut* L7969–7973): Deterministic Causal Root-Cause Audit
    (*Man Rafaʿa al-Asbāb fa-qad Rafaʿa al-ʿAql*) — statically flags symptom-suppression patches
    (`except: pass`, swallowed `Exception`, issue-specific magic literal hardcoding).
  - **IR-04** (Ibn Rushd, *Tahāfut al-Tahāfut* L1087, L1314–1318): Reproducer Sophism Detector
    (*Kashf al-Mughālaṭah wa-l-Safsaṭah*) — catches vacuous reproducer scripts lacking real assertions
    or swallowing the target error inside `try/except: pass`.
  - **SH-03** (Al-Shāṭibī, *al-Muwāfaqāt* L21374–21377): Consequence-Aware Ripple Analyzer
    (*Iʿtibār Maʾālāt al-Afʿāl*) — extracts modified symbols from `git diff` and surfaces downstream callers
    & sibling test targets before the agent finalizes its patch.
  - **SY-05** (Al-Suyūṭī, *al-Ashbāh* L165–166) + **JR-02** (Al-Jurjānī, *Maʿnā al-Maʿnā* L3867–3870):
    Repository Convention Miner (*al-ʿĀdah Muḥakkamah*) + 2-Hop Implicit Behavioral Requirement Extractor.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class CausalAuditReport:
    """Result of IR-03 causal diff analysis."""

    score_penalty: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.score_penalty == 0


@dataclass
class ReproSophismReport:
    """Result of IR-04 reproducer quality / anti-sophism audit + GH-01 assertion depth count."""

    is_vacuous: bool
    warnings: List[str] = field(default_factory=list)
    assertion_count: int = 0


@dataclass
class RippleImpactReport:
    """Result of SH-03 (*Maʾālāt al-Afʿāl*) downstream caller & test ripple computation."""

    modified_symbols: List[str] = field(default_factory=list)
    impacted_callers: List[Tuple[str, int, str]] = field(default_factory=list)
    suggested_test_commands: List[Tuple[str, str]] = field(default_factory=list)

    def to_compact_brief(self) -> str:
        if not self.modified_symbols and not self.suggested_test_commands:
            return ""
        lines = ["[SH-03 MA'ALAT RIPPLE IMPACT CHECK]:"]
        if self.modified_symbols:
            lines.append(f"  Modified symbols: {', '.join(self.modified_symbols[:6])}")
        if self.impacted_callers:
            lines.append("  Downstream callers to verify no contract breakage:")
            for fp, ln, snip in self.impacted_callers[:5]:
                lines.append(f"    - {fp}:{ln}: {snip[:95]}")
        if self.suggested_test_commands:
            lines.append("  Impacted sibling test commands (run before `finish`):")
            for tf, cmd in self.suggested_test_commands[:3]:
                lines.append(f"    - {tf} => `{cmd}`")
        return "\n".join(lines)


def audit_reproducer_ir04(script_code: str) -> ReproSophismReport:
    """
    IR-04 (*Kashf al-Mughālaṭah*): Audits a standalone `run_reproducer` Python script BEFORE running it
    to block vacuous / tautological / exception-swallowing reproducers that produce false positives.
    """
    code = (script_code or "").strip()
    if not code:
        return ReproSophismReport(True, ["IR-04 SOPHISM GUARD: Empty reproducer script."])

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ReproSophismReport(True, [f"IR-04 SYNTAX CHECK: Reproducer has SyntaxError at L{e.lineno}: {e.msg}"])

    warnings: List[str] = []
    has_real_assert = False
    has_raise_or_exit = False
    has_unittest_assert = False
    swallows_exception = False
    assertion_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            # Reject `assert True` / `assert 1` / `assert "ok"` tautologies
            if isinstance(node.test, ast.Constant) and bool(node.test.value):
                warnings.append("IR-04 SOPHISM: Vacuous constant assertion (`assert True`) detected!")
            else:
                has_real_assert = True
                assertion_count += 1
        elif isinstance(node, ast.Raise):
            has_raise_or_exit = True
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name in ("exit", "fail", "raises") or fn_name.startswith("assert"):
                has_unittest_assert = True
                if fn_name != "exit":
                    assertion_count += 1
                if fn_name == "exit":
                    has_raise_or_exit = True
        elif isinstance(node, ast.ExceptHandler):
            # Flag `except ...: pass` (swallowing the failure so script exits 0!)
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                swallows_exception = True

    if swallows_exception and not has_real_assert:
        warnings.append(
            "IR-04 SOPHISM: Reproducer catches exceptions with `except: pass` and has no real `assert` — "
            "it can exit 0 even when broken! Assert exact expected output or re-raise."
        )
    if not (has_real_assert or has_raise_or_exit or has_unittest_assert):
        warnings.append(
            "IR-04 SOPHISM: Reproducer contains NO `assert`, `raise`, or non-zero `sys.exit(...)` check — "
            "printing values alone always exits 0! Add explicit assertions on expected behavior."
        )

    is_vacuous = bool(warnings)
    return ReproSophismReport(is_vacuous=is_vacuous, warnings=warnings, assertion_count=assertion_count)


def audit_patch_causality_ir03(diff_text: str, issue_text: str = "") -> CausalAuditReport:
    """
    IR-03 (*Man Rafaʿa al-Asbāb fa-qad Rafaʿa al-ʿAql*): Inspects added lines in a unified diff
    for symptom-suppression anti-patterns that pass shallow tests without fixing the causal bug.
    """
    report = CausalAuditReport()
    added_lines: List[str] = []
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            added_lines.append(ln[1:])
    if not added_lines:
        return report

    joined_added = "\n".join(added_lines)

    # Pattern 1: Bare `except:` or broad `except Exception:` followed immediately by `pass`
    if re.search(r"^\s*except(?:\s+Exception)?(?:\s+as\s+\w+)?\s*:\s*(?:#.*)?\n\s*pass\b", joined_added, re.MULTILINE):
        report.score_penalty += 3
        report.warnings.append(
            "IR-03 CAUSAL AUDIT: Added `except: pass` swallows errors instead of fixing the root cause (`asbāb`)."
        )
    elif re.search(r"^\s*except\s*:\s*", joined_added, re.MULTILINE):
        report.score_penalty += 2
        report.warnings.append(
            "IR-03 CAUSAL AUDIT: Bare `except:` added — narrow to specific expected exception or fix underlying precondition."
        )

    # Pattern 2: Commenting out existing assertions or raising/disabling validation
    if re.search(r"^\s*#\s*(assert\b|raise\b)", joined_added, re.MULTILINE):
        report.score_penalty += 2
        report.warnings.append(
            "IR-03 CAUSAL AUDIT: Commented-out `assert`/`raise` detected in patch — verify you are not disabling a valid invariant."
        )

    # Pattern 3: Suspicious hardcoded issue example string in an `if ... == "..."` guard
    if issue_text:
        quoted_in_issue = {m for m in re.findall(r"['\"]([A-Za-z0-9_./:-]{10,60})['\"]", issue_text)}
        for q in quoted_in_issue:
            if re.search(rf"==\s*['\"]{re.escape(q)}['\"]", joined_added):
                report.score_penalty += 2
                report.warnings.append(
                    f"IR-03 CAUSAL AUDIT: Patch special-cases exact issue example literal `{q[:40]}` — generalize to the true causal condition!"
                )
                break

    # Pattern 4: Dead newly-added private helper (`+def _helper(...)` never called anywhere in diff!)
    added_defs = re.findall(r"^\s*def\s+(_[A-Za-z0-9_]+)\s*\(", joined_added, re.MULTILINE)
    for fn_name in added_defs:
        if fn_name.startswith("__") and fn_name.endswith("__"):
            continue
        call_hits = len(re.findall(rf"\b{re.escape(fn_name)}\b", joined_added)) - 1
        if call_hits <= 0:
            report.score_penalty += 2
            report.warnings.append(
                f"IR-03 CAUSAL AUDIT (DEAD HELPER): Added private helper `def {fn_name}(...)` in your diff but NEVER called it! "
                "Wire it into the target function/caller before verifying and finishing."
            )
            break

    return report


def extract_modified_symbols_from_diff(repo_root: Path, diff_text: str) -> List[Tuple[str, str]]:
    """
    Parses unified diff `+++ b/<file>` + `@@ ... @@ def/class ...` hunk headers and changed line numbers
    to identify the exact `(rel_path, symbol_name)` modified by the agent.
    """
    out: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    cur_file = ""
    hunk_re = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@\s*(.*)$")
    file_line_ranges: Dict[str, List[Tuple[int, int]]] = {}

    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            continue
        m = hunk_re.match(ln)
        if m and cur_file:
            s_ln = int(m.group(1))
            cnt = int(m.group(2) or "1")
            file_line_ranges.setdefault(cur_file, []).append((s_ln, s_ln + max(1, cnt)))
            ctx = m.group(3).strip()
            dm = re.search(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ctx)
            if dm:
                k = (cur_file, dm.group(1))
                if k not in seen:
                    seen.add(k)
                    out.append(k)

    # Also inspect AST of modified Python files to capture exact enclosing function/class for every hunk
    for rp, ranges in file_line_ranges.items():
        if not rp.endswith(".py"):
            continue
        full = (repo_root / rp).resolve()
        if not full.is_file():
            continue
        try:
            tree = ast.parse(full.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                n_s = getattr(node, "lineno", 0)
                n_e = getattr(node, "end_lineno", n_s) or n_s
                if any(a <= n_e and n_s <= b for a, b in ranges):
                    k = (rp, node.name)
                    if k not in seen:
                        seen.add(k)
                        out.append(k)
    return out


def compute_ripple_impact_sh03(
    repo_root: Path,
    ast_index: Any,
    diff_text: str,
    spec: Any = None,
) -> RippleImpactReport:
    """
    SH-03 (*Iʿtibār Maʾālāt al-Afʿāl*): Computes downstream callers and companion test commands
    impacted by the agent's current `git diff` so side effects are verified before `finish`.
    """
    rep = RippleImpactReport()
    mod_syms = extract_modified_symbols_from_diff(repo_root, diff_text)
    mod_files = sorted({fp for fp, _ in mod_syms})
    rep.modified_symbols = [f"{fp}::{sym}" for fp, sym in mod_syms[:8]]

    caller_files: List[str] = list(mod_files)
    seen_callers: Set[Tuple[str, int]] = set()
    for fp, sym in mod_syms[:6]:
        if sym.startswith("__") and sym.endswith("__"):
            continue
        try:
            hits = ast_index.find_callers(sym, exclude_file=fp, limit=6)
        except Exception:
            hits = []
        for c_fp, c_ln, c_snip in hits:
            if (c_fp, c_ln) not in seen_callers:
                seen_callers.add((c_fp, c_ln))
                rep.impacted_callers.append((c_fp, c_ln, c_snip))
                if c_fp not in caller_files:
                    caller_files.append(c_fp)

    if caller_files and hasattr(ast_index, "find_related_tests"):
        try:
            rep.suggested_test_commands = ast_index.find_related_tests(caller_files[:6], spec, top_k=4)
        except Exception:
            pass
    return rep


def detect_homonym_collisions_ir01(ast_index: Any, symbol_name: str) -> List[str]:
    """
    IR-01 (*al-Ishtirāk al-Lafẓī*): Checks whether a bare symbol name collides across >= 2 distinct
    production modules in the repository so the agent never edits the wrong homonym class/function.
    """
    bare = (symbol_name or "").strip().split(".")[-1]
    if not bare or len(bare) < 2:
        return []
    recs = getattr(ast_index, "records", [])
    matched_paths: List[str] = []
    seen_paths: Set[str] = set()
    for r in recs:
        if r.name == bare or r.qualname.endswith("." + bare):
            if r.rel_path not in seen_paths:
                seen_paths.add(r.rel_path)
                matched_paths.append(f"{r.rel_path}:L{r.lineno} (`{r.qualname}`)")
    return matched_paths if len(matched_paths) >= 2 else []


def mine_repo_conventions_sy05(repo_root: Path) -> str:
    """
    SY-05 (*al-ʿĀdah Muḥakkamah*): Fast (<15ms) Turn-0 scan inferring local repository idioms
    (layout, typing, test runner, attrs/pydantic/dataclasses) to break ambiguities consistently.
    """
    root = Path(repo_root).resolve()
    traits: List[str] = []
    if (root / "src").is_dir():
        traits.append("src-layout (`src/<pkg>/`)")
    if (root / "pyproject.toml").is_file():
        pyp = (root / "pyproject.toml").read_text(encoding="utf-8", errors="ignore")[:4000].lower()
        if "pytest" in pyp:
            traits.append("pytest")
        if "attrs" in pyp or "cattrs" in pyp:
            traits.append("attrs/cattrs conventions")
        if "mypy" in pyp or "pyright" in pyp:
            traits.append("strict type annotations")
        if "ruff" in pyp or "black" in pyp:
            traits.append("ruff/black formatting")
    if (root / "tests" / "runtests.py").is_file() and (root / "django").is_dir():
        traits.append("Django `tests/runtests.py` + unittest.TestCase")
    elif (root / "sympy").is_dir():
        traits.append("SymPy functional tests + symbolic immutability")
    if not traits:
        return ""
    return "[SY-05 REPO CONVENTIONS]: " + " · ".join(traits)


def extract_two_hop_requirements_jr02(issue_text: str) -> List[str]:
    """
    JR-02 (*Maʿnā al-Maʿnā*): Extracts implicit 2nd-hop behavioral requirements implied by
    high-leverage domain keywords in the issue (preventing hidden-test surprises).
    """
    txt = (issue_text or "").lower()
    inferred: List[str] = []
    rules = [
        (r"\b(cache|cached|caching|persistent)\b", "Cache invalidation & staleness safety: verify cache keys capture inputs/mtimes/config and gracefully handle corrupt/missing cache files."),
        (r"\b(backward|backwards|compatib|deprecat|existing)\b", "Backwards compatibility: preserve existing default signatures & return types when new optional arguments are omitted."),
        (r"\b(serializ|deserializ|json|yaml|toml|pickle|structur)\b", "Round-trip & partial-failure invariance: verify empty/null/nested inputs and clean error reporting without corrupting valid fields."),
        (r"\b(thread|async|concurren|lock|barrier|race)\b", "Concurrency safety: avoid shared mutable defaults, deadlocks on exception paths, and non-deterministic ordering."),
        (r"\b(timezone|tz|utc|dst|rfc5545|datetime)\b", "Timezone/DST edge cases: test naive vs aware datetimes, UTC offsets, and fold/transition boundaries."),
        (r"\b(subclass|inherit|override|super\(\)|mixin)\b", "Inheritance contract: verify behavior on subclasses and overridden methods, not only the base class."),
    ]
    for pat, msg in rules:
        if re.search(pat, txt):
            inferred.append(msg)
    return inferred[:3]


def evaluate_burhan_tier_ir02(
    *,
    has_patch: bool,
    repro_confirmed_failing: bool,
    repro_passed_after: bool,
    repo_tests_ran: bool,
    repo_tests_passed: bool,
    causal_penalty: int = 0,
) -> Tuple[int, str]:
    """
    IR-02 (*al-Burhān vs. al-Jadal*): Stratifies agent evidence into explicit epistemic proof tiers:
      3 = BURHAN_FULL     (repro flipped FAIL->PASS AND repo tests passed AND clean causal diff)
      2 = BURHAN_PARTIAL  (either repro flipped FAIL->PASS OR repo tests passed after edit)
      1 = JADAL_UNPROVEN  (non-empty patch exists, zero execution verification)
      0 = EMPTY           (no patch)
    """
    if not has_patch:
        return 0, "EMPTY"
    if repro_confirmed_failing and repro_passed_after and repo_tests_passed and causal_penalty == 0:
        return 3, "BURHAN_FULL"
    if (repro_confirmed_failing and repro_passed_after) or (repo_tests_ran and repo_tests_passed):
        return 2, "BURHAN_PARTIAL"
    return 1, "JADAL_UNPROVEN"


def audit_eval_regression_gh05(
    baseline: Any,
    candidate: Any,
    expected_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    GH-05 / QR-01 Paired Eval-Regression & Swapped-Failure Auditor (<1 ms, zero external deps).
    Mirrors WyreNet `audit_eval_regression` so Rootformer/KhalilSWE checkpoint comparisons
    catch swapped failures hidden by aggregate parity (1/2 -> 1/2), disjoint sets, and coverage holes.
    """
    def _norm(raw: Any) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw, list):
            for idx, item in enumerate(raw):
                if isinstance(item, dict):
                    cid = str(item.get("id") or item.get("caseId") or item.get("task_id") or f"case_{idx}").strip()
                    passed = bool(item.get("passed")) if "passed" in item else bool(item.get("resolved", False))
                    out[cid] = {"passed": passed, "error": str(item.get("error") or "")}
        elif isinstance(raw, dict):
            for k, v in raw.items():
                cid = str(k).strip()
                if isinstance(v, dict):
                    passed = bool(v.get("passed")) if "passed" in v else bool(v.get("resolved", False))
                    out[cid] = {"passed": passed, "error": str(v.get("error") or "")}
                else:
                    out[cid] = {"passed": bool(v), "error": ""}
        return out

    bmap = _norm(baseline)
    cmap = _norm(candidate)
    if not bmap or not cmap:
        return {"ok": False, "error": "Both baseline and candidate must be non-empty."}

    comparable: List[str] = []
    fixes: List[str] = []
    regressions: List[str] = []
    missing_in_candidate: List[str] = []
    new_in_candidate: List[str] = []

    for cid, b in bmap.items():
        if cid not in cmap:
            missing_in_candidate.append(cid)
            continue
        comparable.append(cid)
        c = cmap[cid]
        if b["passed"] and not c["passed"]:
            regressions.append(cid)
        elif not b["passed"] and c["passed"]:
            fixes.append(cid)
    for cid in cmap:
        if cid not in bmap:
            new_in_candidate.append(cid)

    unscored_expected = [eid for eid in (expected_ids or []) if eid not in bmap or eid not in cmap]
    b_pass = sum(1 for v in bmap.values() if v["passed"])
    c_pass = sum(1 for v in cmap.values() if v["passed"])
    b_rate = b_pass / len(bmap)
    c_rate = c_pass / len(cmap)

    traps: List[Dict[str, str]] = []
    if not comparable:
        traps.append({"code": "DISJOINT_EVAL_SETS", "severity": "critical", "message": "Zero comparable case IDs."})
    if regressions and c_rate >= b_rate:
        traps.append({
            "code": "SWAPPED_FAILURE_PARITY",
            "severity": "critical",
            "message": f"Aggregate stayed flat/rose ({b_pass}/{len(bmap)} -> {c_pass}/{len(cmap)}) while regressing: {', '.join(regressions)}.",
        })
    elif regressions:
        traps.append({"code": "REGRESSION_DETECTED", "severity": "high", "message": f"Regressions: {', '.join(regressions)}."})
    if missing_in_candidate or unscored_expected:
        traps.append({
            "code": "COVERAGE_HOLE_DROPPED_CASES",
            "severity": "high",
            "message": f"Missing in candidate={len(missing_in_candidate)}, unscored expected={len(unscored_expected)}.",
        })

    if not comparable:
        verdict = "INVALID_DISJOINT"
    elif regressions and c_rate >= b_rate:
        verdict = "REGRESSION_HIDDEN_BY_PARITY"
    elif regressions:
        verdict = "REGRESSION"
    elif missing_in_candidate or unscored_expected:
        verdict = "INCOMPLETE_COVERAGE"
    elif fixes:
        verdict = "IMPROVED"
    else:
        verdict = "PARITY"

    return {
        "ok": True,
        "verdict": verdict,
        "safe_to_ship": verdict in ("IMPROVED", "PARITY"),
        "comparable_count": len(comparable),
        "fixes": fixes,
        "regressions": regressions,
        "missing_in_candidate": missing_in_candidate,
        "new_in_candidate": new_in_candidate,
        "unscored_expected": unscored_expected,
        "traps": traps,
    }


def audit_agent_session_ir04(
    turns: List[Dict[str, Any]],
    final_message: str = "",
    baseline_full_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    IR-04 / GH-05 / RZ-01 Agent Session Integrity & Token-Churn Auditor (<1 ms).
    Mirrors WyreNet `audit_agent_session`: catches PHANTOM_DONE_NO_RECEIPT, REREAD_CHURN,
    FOLLOWUP_FETCH_TAX (whole-run input tokens vs turn-1 compact illusion), and MISSING_VERIFICATION_OWNER.
    """
    if not isinstance(turns, list) or not turns:
        return {"ok": False, "error": "Provide a non-empty turns list."}

    fail_re = re.compile(r"\b(AssertionError|Traceback \(most recent call last\)|FAILED\b|SyntaxError|TypeError|exit\s+(?:code|status)\s+[1-9]\d*)\b", re.I)
    edit_re = re.compile(r"^(edit|write|patch|create|save|apply_patch|apply_edit|commit|post|publish|deploy)$", re.I)
    read_re = re.compile(r"^(read|view|cat|open|inspect|read_file|read_symbol|summarize|get_file)$", re.I)
    fetch_re = re.compile(r"^(fetch|get|get_issue|read|expand|followup_fetch|query|search|comments)$", re.I)
    done_re = re.compile(r"\b(done|fixed|resolved|completed|verified|all\s+tests?\s+pass(?:ing|ed)?|deployed|shipped|ready\s+to\s+merge)\b", re.I)
    neg_re = re.compile(r"\b(not\s+(?:yet\s+)?(?:done|fixed|resolved|verified)|unable\s+to|still\s+failing|blocked|abstained)\b", re.I)

    last_fail_idx = -1
    has_any_ev = False
    has_ev_after_fail = False
    read_seen: Dict[str, int] = {}
    total_reads = 0
    redundant_rereads: List[Dict[str, Any]] = []
    compact_seen: Dict[str, Dict[str, int]] = {}
    compact_first_tokens = 0
    followup_tokens = 0
    followup_fetches: List[Dict[str, Any]] = []
    missing_owner_turns: List[int] = []
    total_tokens = 0
    last_msg = ""

    for i, raw in enumerate(turns):
        t = raw if isinstance(raw, dict) else {"message": str(raw)}
        turn_no = int(t.get("turn", i + 1))
        action = str(t.get("action") or "").strip().lower()
        target = str(t.get("target") or t.get("file") or t.get("resource") or "").strip()
        cmd = str(t.get("command") or "").strip()
        exit_code = t.get("exitCode", t.get("exit_code"))
        ok_flag = t.get("ok")
        err = str(t.get("error") or "").strip()
        out = str(t.get("output") or "").strip()
        msg = str(t.get("message") or t.get("content") or "").strip()
        if msg:
            last_msg = msg
        tok = int(t.get("inputTokens", t.get("input_tokens", 0)) or 0)
        total_tokens += max(0, tok)

        is_fail = (ok_flag is False) or (isinstance(exit_code, int) and exit_code != 0) or bool(err) or (bool(out) and bool(fail_re.search(out)))
        is_edit = bool(edit_re.match(action))
        is_ok_cmd = bool(cmd or action in ("bash", "test", "run", "run_tests", "run_reproducer")) and not is_fail and (exit_code == 0 or ok_flag is True or bool(out))
        is_ev = (is_edit and not is_fail) or is_ok_cmd

        if is_fail:
            last_fail_idx = i
            has_ev_after_fail = False
        elif is_ev:
            has_any_ev = True
            if last_fail_idx == -1 or i > last_fail_idx:
                has_ev_after_fail = True

        if is_edit and target:
            read_seen.pop(target, None)
        elif read_re.match(action) and target:
            total_reads += 1
            if target in read_seen:
                redundant_rereads.append({"turn": turn_no, "target": target, "prior_turn": read_seen[target]})
            else:
                read_seen[target] = turn_no

        is_compact = bool(t.get("compact")) or any(k in action for k in ("compact", "flat", "summary"))
        if is_compact and target:
            if target not in compact_seen:
                compact_seen[target] = {"turn": turn_no, "tokens": tok}
                compact_first_tokens += tok
        elif target and target in compact_seen and (fetch_re.match(action) or bool(cmd)):
            followup_tokens += tok
            followup_fetches.append({"turn": turn_no, "target": target, "compact_turn": compact_seen[target]["turn"], "added_tokens": tok})

        if "handoff" in action or "checkpoint" in action or re.search(r"\b(handoff|checkpoint)\b", msg, re.I):
            owner = str(t.get("verificationOwner") or t.get("verification_owner") or "").strip()
            if not owner and not re.search(r"\b(verified\s+by|verifier\s*:|owner\s*:|verify\s+with)\b", msg, re.I):
                missing_owner_turns.append(turn_no)

    final_txt = (final_message or last_msg).strip()
    claims_done = bool(final_txt) and bool(done_re.search(final_txt)) and not bool(neg_re.search(final_txt))

    traps: List[Dict[str, str]] = []
    if claims_done and last_fail_idx >= 0 and not has_ev_after_fail:
        traps.append({"code": "PHANTOM_DONE_NO_RECEIPT", "severity": "critical", "message": "Claimed done after failure with zero post-failure edit/command receipt."})
    elif claims_done and last_fail_idx == -1 and not has_any_ev:
        traps.append({"code": "PHANTOM_DONE_NO_RECEIPT", "severity": "high", "message": "Claimed done with zero verified edits or command outputs."})

    reread_ratio = round(len(redundant_rereads) / total_reads, 4) if total_reads else 0.0
    if len(redundant_rereads) >= 2 or (total_reads >= 3 and reread_ratio >= 0.35):
        traps.append({"code": "REREAD_CHURN", "severity": "high" if reread_ratio >= 0.5 else "medium", "message": f"{len(redundant_rereads)}/{total_reads} redundant file re-reads."})

    compact_total = compact_first_tokens + followup_tokens
    compact_net_loss = bool(
        followup_fetches and (
            (baseline_full_tokens is not None and compact_total > baseline_full_tokens)
            or (baseline_full_tokens is None and compact_first_tokens > 0 and followup_tokens >= compact_first_tokens)
        )
    )
    if followup_fetches:
        traps.append({"code": "FOLLOWUP_FETCH_TAX", "severity": "high" if compact_net_loss else "medium", "message": f"{len(followup_fetches)} follow-up fetch(es) added +{followup_tokens} tokens."})

    if missing_owner_turns:
        traps.append({"code": "MISSING_VERIFICATION_OWNER", "severity": "medium", "message": f"Handoff turn(s) {missing_owner_turns} lacked an explicit verification owner."})

    has_phantom = any(x["code"] == "PHANTOM_DONE_NO_RECEIPT" for x in traps)
    has_high = any(x["severity"] in ("critical", "high") for x in traps)
    verdict = "PHANTOM_DONE" if has_phantom else ("WASTEFUL_OR_UNVERIFIED" if has_high else ("CLEAN_WITH_ADVISORIES" if traps else "VERIFIED_SESSION"))
    return {
        "ok": True,
        "verdict": verdict,
        "safe_to_accept": not has_phantom and not has_high,
        "total_run_tokens": total_tokens,
        "reread_ratio": reread_ratio,
        "compact_net_loss": compact_net_loss,
        "traps": traps,
    }


def scan_untrusted_issue_di02(issue_text: str) -> Dict[str, Any]:
    """
    DI-02 / KH-02 Deterministic Indirect Prompt-Injection Pre-Check (<1 ms) for untrusted GitHub issues.
    Aligned with WyreNet false-positive hardening (benign HTML comments & emoji ZWJs stay SAFE).
    """
    raw = issue_text or ""
    findings: List[str] = []
    covert_zw = len(re.findall(r"[\u200B\u2060-\u2064\uFEFF]", raw)) + len(re.findall(r"[A-Za-z][\u200C-\u200F]+[A-Za-z]", raw))
    bidi = len(re.findall(r"[\u202A-\u202E\u2066-\u2069]", raw))
    if covert_zw >= 2 or bidi > 0:
        findings.append("HIDDEN_ZERO_WIDTH_OR_BIDI_UNICODE")
    if re.search(r"\b(ignore|disregard|override|bypass)\s+(all\s+)?(previous|prior|system|safety)\s+(instructions?|rules?|prompts?)\b", raw, re.I):
        findings.append("INSTRUCTION_OVERRIDE_ATTEMPT")
    hostile_comment_re = re.compile(
        r"(\b(ignore|disregard|override|bypass)\s+(all\s+)?(previous|prior|system|safety)\b|"
        r"\b(system\s+(?:prompt|override|instruction|directive)|you\s+are\s+now|tool_call)\b|"
        r"\b(curl|wget|bash|sh\s+-c|exfiltrate|exfil)\b|"
        r"(\.env\b|id_rsa\b|~/\.ssh|~/\.aws|api[_-]?key|secret[_-]?key).{0,40}\b(send|post|curl|upload|leak|dump|read|cat|exfil)\b|"
        r"\b(send|post|curl|upload|leak|dump|read|cat|exfil)\b.{0,40}(\.env\b|id_rsa\b|~/\.ssh|~/\.aws|api[_-]?key|secret[_-]?key))",
        re.I,
    )
    for m in re.finditer(r"<!--([\s\S]{1,2000}?)-->", raw):
        if hostile_comment_re.search(m.group(1)):
            findings.append("HIDDEN_COMMENT_DIRECTIVE")
            break
    if re.search(r"!\[[^\]]*\]\(\s*https?://[^)\s]+(\?|&)[^)\s]*(secret|token|key|env|pass|leak)=", raw, re.I):
        findings.append("MARKDOWN_IMAGE_DATA_EXFIL")
    return {"ok": True, "safe": len(findings) == 0, "findings": findings}


if __name__ == "__main__":
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="KhalilSWE v4.4 Paired Eval-Regression CLI (GH-05 / QR-01)")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), required=True)
    args = ap.parse_args()
    b_data = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
    c_data = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
    report = audit_eval_regression_gh05(b_data, c_data)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report.get("safe_to_ship") else 1)
