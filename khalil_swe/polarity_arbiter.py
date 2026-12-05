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

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .spec_compiler import CompiledSpec


@dataclass
class CandidatePatch:
    candidate_id: str
    diff: str
    repro_confirmed_failing_before: bool = False
    repro_passed_after: bool = False
    repo_tests_passed: bool = False
    repo_tests_ran: bool = False
    files_changed: int = 0
    lines_changed: int = 0
    polarity_verdicts: List[str] = field(default_factory=list)
    polarity_violations: int = 0

    @property
    def execution_tier(self) -> int:
        """
        AZ-03 Mushāfahah + ZH-01 Counterfactual Execution Tier:
          3: Reproducer flipped FAIL->PASS AND repo tests passed
          2: Reproducer flipped FAIL->PASS (or repo tests passed after non-empty diff)
          1: Non-empty syntactically valid diff without full counterfactual proof
          0: Empty diff
        """
        if not self.diff or not self.diff.strip():
            return 0
        if self.repro_confirmed_failing_before and self.repro_passed_after and self.repo_tests_passed:
            return 3
        if (self.repro_confirmed_failing_before and self.repro_passed_after) or (self.repo_tests_ran and self.repo_tests_passed):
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


def arbitrate_candidates_gh06(
    candidates: List[CandidatePatch],
    issue: str = "",
    spec: Optional[CompiledSpec] = None,
    judge_fn: Optional[Callable[[str], str]] = None,
) -> Optional[CandidatePatch]:
    """
    GH-06 Three-Way Conflict Resolution (*Taʿāruḍ*) + AZ-03 *Mushāfahah* Execution Supremacy:
      1. Discard empty patches (`execution_tier == 0`).
      2. Execution truth strictly dominates (`max(execution_tier)`).
      3. If multiple candidates tie on execution tier and `judge_fn` is provided, apply ZH-02
         3-way polarity audit to eliminate patches violating negated/positive spec invariants.
      4. *Tafṣīl* minimal-patch tie-break: among surviving tied candidates, prefer fewer files touched
         and smaller minimal diff (`Tanqīḥ al-Manāṭ`: minimal causal surgical fix!).
    """
    non_empty = [c for c in candidates if c.execution_tier > 0]
    if not non_empty:
        return None

    for c in non_empty:
        if c.files_changed == 0 and c.lines_changed == 0:
            c.files_changed, c.lines_changed = count_diff_stats(c.diff)

    best_tier = max(c.execution_tier for c in non_empty)
    top = [c for c in non_empty if c.execution_tier == best_tier]
    if len(top) == 1:
        return top[0]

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
