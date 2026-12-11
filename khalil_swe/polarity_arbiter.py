#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
polarity_arbiter.py
===================
Implements:
  - **ZH-02** (Al-Zajjājī, *Ḥurūf al-Maʿānī* L71–75): Strict Polarity-Gated Verdict Protocol
    (*Balā* vs. *Naʿam*) — eliminates sycophantic/ambiguous `Yes/No` LLM judge verdicts on negated
    constraints by enforcing explicit 3-way verdicts:
      * `AFFIRM_POS`  — positive requirement (*Wājib*) is satisfied
      * `REFUTE_NEG`  — (*Balā!*) negative bug/prohibition was violated -> REJECT patch
      * `CONFIRM_NEG` — (*Naʿam!*) prohibition (*Mumtaniʿ*) is cleanly respected -> SAFE
  - **GH-06** (Al-Ghazālī, *al-Mustaṣfā* L14782) + **AZ-03** (*Mushāfahah*): Execution-Truth-First
    Multi-Candidate Conflict Arbitrator (`Mushāfahah` execution dominance -> `ZH-02` polarity check ->
    `Tafṣīl` minimal-diff tie-break -> `Takhyīr` / `Tasāquṭ`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .rushd_auditor import audit_patch_causality_ir03, audit_reproducer_ir04
from .spec_compiler import CompiledSpec


@dataclass
class CandidatePatch:
    candidate_id: str
    diff: str
    repro_confirmed_failing_before: bool = False
    repro_passed_after: bool = False
    repo_tests_passed: bool = False
    repo_tests_ran: bool = False
    finished_cleanly: bool = True
    files_changed: int = 0
    lines_changed: int = 0
    polarity_verdicts: List[str] = field(default_factory=list)
    polarity_violations: int = 0
    causal_penalty: int = 0
    rz02_probe_passed: Optional[bool] = None

    @property
    def execution_tier(self) -> int:
        """
        AZ-03 Mushāfahah + ZH-01 Counterfactual Execution Tier:
          3: Reproducer flipped FAIL->PASS (or post-patch verified) AND repo tests passed
          2: Reproducer passed post-patch (with no failing repo tests) OR repo tests passed after non-empty diff
          1: Non-empty syntactically valid diff without passing verification (or repo_tests_ran and failed)
          0: Empty diff
        """
        if not self.diff or not self.diff.strip():
            return 0
        if self.repo_tests_ran and not self.repo_tests_passed:
            return 1
        if self.repro_confirmed_failing_before and self.repro_passed_after and self.repo_tests_passed:
            return 3
        if self.repro_passed_after and self.repo_tests_passed and self.finished_cleanly:
            return 3
        if self.repro_passed_after or (self.repo_tests_ran and self.repo_tests_passed):
            return 2
        return 1


def build_zh02_polarity_audit_prompt(issue: str, spec: CompiledSpec, diff: str) -> str:
    """Constructs a strict ZH-02 (*Balā / Naʿam*) audit prompt prohibiting ambiguous Yes/No."""
    checks: List[str] = []
    idx = 1
    for c in spec.demorgan_warnings[:3]:
        checks.append(f"C{idx} [NEGATED-DEMORGAN]: Ensure BOTH are avoided -> {c.formal_logic}")
        idx += 1
    for c in spec.negated_constraints[:2]:
        checks.append(f"C{idx} [NEGATED-PROHIBITION]: {c.raw[:140]}")
        idx += 1
    for c in spec.positive_constraints[:3]:
        checks.append(f"C{idx} [POSITIVE-REQUIRED]: {c.raw[:140]}")
        idx += 1
    if not checks:
        checks.append("C1 [POSITIVE-REQUIRED]: Patch directly fixes the root cause described in the issue without side effects.")

    return (
        "You are a strict software verification auditor using the 3-way Polarity Protocol [ZH-02 Bala/Na'am].\n"
        "NEVER reply with bare Yes/No. For EACH check below, output exactly one line:\n"
        "  - For [POSITIVE-REQUIRED]: `C#: AFFIRM_POS` (satisfied) or `C#: REFUTE_POS` (missing/broken)\n"
        "  - For [NEGATED-*]: `C#: CONFIRM_NEG` (prohibition respected) or `C#: REFUTE_NEG` (prohibition violated!)\n"
        "On the final line output: `OVERALL: PASS` or `OVERALL: FAIL`.\n\n"
        f"ISSUE:\n{issue[:1800]}\n\n"
        f"CANDIDATE PATCH:\n```diff\n{diff[:3200]}\n```\n\n"
        "CHECKS:\n" + "\n".join(checks) + "\n"
    )


def parse_zh02_verdicts(raw_judge_output: str) -> tuple[List[str], int]:
    """Parses 3-way ZH-02 polarity lines and counts strict violations (`REFUTE_POS` or `REFUTE_NEG`)."""
    verdicts = re.findall(r"\b(AFFIRM_POS|REFUTE_POS|CONFIRM_NEG|REFUTE_NEG)\b", raw_judge_output or "")
    violations = sum(1 for v in verdicts if v in ("REFUTE_POS", "REFUTE_NEG"))
    if "OVERALL: FAIL" in (raw_judge_output or "").upper() and violations == 0:
        violations = 1
    return verdicts, violations


def count_diff_stats(diff: str) -> tuple[int, int]:
    files = set()
    changed = 0
    for ln in (diff or "").splitlines():
        if ln.startswith("+++ b/"):
            files.add(ln[6:].strip())
        elif (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---")):
            changed += 1
    return len(files), changed


def extract_python_code_block(raw_text: str) -> str:
    """Extracts the first ```python ... ``` (or ``` ... ```) code block from an LLM reply."""
    txt = raw_text or ""
    if "</think>" in txt:
        txt = txt.rsplit("</think>", 1)[-1]
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", txt, re.DOTALL)
    return (m.group(1) if m else txt).strip()


def execute_rz02_differential_probe_on_repo(
    repo: str,
    base_commit: str,
    patch_a: CandidatePatch,
    patch_b: CandidatePatch,
    probe_code: str,
    *,
    cache_dir: Path,
    python_exe: str = "python3",
    timeout: int = 35,
    worktree_fn: Optional[Callable[[str, str, Path, Path], Path]] = None,
) -> Optional[str]:
    """
    RZ-02 (*Imtināʿ al-Tarjīḥ bilā Murajjiḥ*) Live Execution Oracle:
      1. Validates `probe_code` with IR-04 (rejects vacuous / assertion-free probes!).
      2. Checks out two clean isolated temp worktrees at `base_commit`, applies `patch_a` and `patch_b`,
         and executes `probe_code` against BOTH (auto-bootstrapping minimal Django settings if Django).
      3. Returns `patch_a.candidate_id` iff Patch A passes (`rc==0`) AND Patch B fails (`rc!=0`),
         `patch_b.candidate_id` iff Patch B passes AND Patch A fails, else `None` (no false preference!).
    """
    code = extract_python_code_block(probe_code)
    if not code or audit_reproducer_ir04(code).is_vacuous:
        return None

    from .swebench_harness import checkout_clean_worktree
    from .zajjaji_debugger import _DJANGO_AUTO_BOOTSTRAP

    wt_builder = worktree_fn or (lambda rp, bc, dst, cd: checkout_clean_worktree(rp, bc, dst, cache_dir=cd))
    tmp_root = Path(tempfile.mkdtemp(prefix="khalil_rz02_"))
    try:
        rcs: List[int] = []
        for idx, cand in enumerate((patch_a, patch_b)):
            wt = tmp_root / f"wt_{idx}"
            wt_builder(repo, base_commit, wt, cache_dir)
            diff_txt = cand.diff if cand.diff.endswith("\n") else (cand.diff + "\n")
            ap = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=diff_txt,
                cwd=str(wt),
                capture_output=True,
                text=True,
                timeout=20,
            )
            if ap.returncode != 0:
                rcs.append(99)
                continue
            is_dj = (wt / "tests" / "runtests.py").is_file() and (wt / "django").is_dir()
            run_code = code
            if is_dj and "settings.configure" not in code and "DJANGO_SETTINGS_MODULE" not in code:
                run_code = _DJANGO_AUTO_BOOTSTRAP + "\n" + code
            script_p = wt / "_khalil_rz02_probe.py"
            script_p.write_text(run_code, encoding="utf-8")
            env = os.environ.copy()
            pp = [str(wt)]
            if (wt / "src").is_dir():
                pp.insert(0, str(wt / "src"))
            if is_dj and (wt / "tests").is_dir():
                pp.append(str(wt / "tests"))
            pydeps = Path(__file__).resolve().parent / ".pydeps"
            if pydeps.is_dir():
                pp.append(str(pydeps))
            if env.get("PYTHONPATH"):
                pp.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = ":".join(pp)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                cp = subprocess.run(
                    [python_exe, str(script_p)],
                    cwd=str(wt),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                rcs.append(cp.returncode)
            except subprocess.TimeoutExpired:
                rcs.append(124)

        if rcs[0] == 0 and rcs[1] != 0:
            return patch_a.candidate_id
        if rcs[1] == 0 and rcs[0] != 0:
            return patch_b.candidate_id
        return None
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_rz02_differential_probe_prompt(issue: str, patch_a: CandidatePatch, patch_b: CandidatePatch) -> str:
    """
    RZ-02 (*Imtināʿ al-Tarjīḥ bilā Murajjiḥ*): Prompts an LLM to synthesize ONE self-contained Python
    discriminating probe script (*murajjiḥ munfaṣil*) that passes on the semantically correct patch
    and FAILS (non-zero exit / AssertionError) on the flawed patch!
    """
    return (
        "Two candidate patches both passed local checks, creating a tie.\n"
        "By RZ-02 (Imtina' al-Tarjih bila Murajjih — zero arbitrary tie-breaking), write ONE short, "
        "self-contained Python verification script that directly tests the EXACT behavioral difference "
        "between Patch A and Patch B against the issue specification (including edge cases).\n"
        "The script MUST use real `assert` statements and exit 0 ONLY on the correct behavior.\n"
        "Output ONLY a ```python ... ``` block.\n\n"
        f"ISSUE:\n{issue[:1800]}\n\n"
        f"PATCH A ({patch_a.candidate_id}):\n```diff\n{patch_a.diff[:2400]}\n```\n\n"
        f"PATCH B ({patch_b.candidate_id}):\n```diff\n{patch_b.diff[:2400]}\n```\n"
    )


def arbitrate_candidates_gh06(
    candidates: List[CandidatePatch],
    issue: str = "",
    spec: Optional[CompiledSpec] = None,
    judge_fn: Optional[Callable[[str], str]] = None,
    rz02_diff_probe_fn: Optional[Callable[[CandidatePatch, CandidatePatch], Optional[str]]] = None,
) -> Optional[CandidatePatch]:
    """
    KhalilSWE v4.0 Multi-Candidate Arbitrator (`AZ-03 + IR-02 + IR-03 + RZ-02 + ZH-02 + GH-06`):
      1. Discard empty patches (`execution_tier == 0`).
      2. Execution truth strictly dominates (`IR-02 Burhān > Jadal`: `max(execution_tier)`).
      3. Penalize symptom-suppression diffs (`IR-03` causal audit: bare `except: pass`, hardcoded literals).
      4. If tied top candidates remain and `rz02_diff_probe_fn` is provided, execute a discriminating
         external probe (*RZ-02 murajjiḥ munfaṣil*) returning the winning `candidate_id`.
      5. If still tied and `judge_fn` is provided, apply `ZH-02` 3-way polarity audit.
      6. Final *Tafṣīl* / *Tanqīḥ* minimal-patch tie-break (fewer files touched, minimal surgical lines).
    """
    non_empty = [c for c in candidates if c.execution_tier > 0]
    if not non_empty:
        return None

    for c in non_empty:
        if c.files_changed == 0 and c.lines_changed == 0:
            c.files_changed, c.lines_changed = count_diff_stats(c.diff)
        if c.causal_penalty == 0:
            c.causal_penalty = audit_patch_causality_ir03(c.diff, issue_text=issue).score_penalty

    best_tier = max(c.execution_tier for c in non_empty)
    top = [c for c in non_empty if c.execution_tier == best_tier]
    if len(top) == 1:
        return top[0]

    # IR-03 Causal Purity Preference among equal execution tiers
    min_pen = min(c.causal_penalty for c in top)
    top = [c for c in top if c.causal_penalty == min_pen]
    if len(top) == 1:
        return top[0]

    # Prefer cleanly finished trajectories (`finished_cleanly=True`) over truncated Turn-20 rollouts
    # whose last verification turn failed mid-flight!
    if any(c.finished_cleanly for c in top):
        top = [c for c in top if c.finished_cleanly]
    if len(top) == 1:
        return top[0]

    # RZ-02 Forced Differential Probe (*Murajjiḥ Munfaṣil*) to break ties by live execution
    if rz02_diff_probe_fn is not None and len(top) >= 2:
        win_id = rz02_diff_probe_fn(top[0], top[1])
        if win_id:
            for c in top:
                if c.candidate_id == win_id:
                    c.rz02_probe_passed = True
                    return c

    # Run ZH-02 Polarity Audit on tied top candidates if judge is supplied
    if judge_fn is not None and spec is not None:
        for c in top:
            prompt = build_zh02_polarity_audit_prompt(issue, spec, c.diff)
            raw = judge_fn(prompt)
            c.polarity_verdicts, c.polarity_violations = parse_zh02_verdicts(raw)
        min_viol = min(c.polarity_violations for c in top)
        top = [c for c in top if c.polarity_violations == min_viol]

    # Final Tanqīḥ minimal-patch tie-break (prefer surgical 1-file minimal diffs over sprawling rewrites)
    top.sort(key=lambda c: (c.files_changed, c.lines_changed, c.candidate_id))
    return top[0]
