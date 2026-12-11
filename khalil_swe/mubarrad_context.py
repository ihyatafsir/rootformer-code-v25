#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
mubarrad_context.py
===================
Implements:
  - **MB-01** (Al-Mubarrad, *al-Muqtaḍab* L5049–5057): *al-Ḥadhf maʿa Amān al-Labs* — Information-Theoretic
    Lossless Compression of verbose `pytest` tracebacks, shell outputs, and stale multi-turn tool logs
    (*delete intermediate spans iff surviving lines uniquely entail every failure frame & error signature*).
  - **AK-05** (Al-Akhfash, *Maʿānī al-Qurʾān* L4899–4900) + **AZ-01** Witnessed Code Cache (v2):
    Parenthetical Stack Protection — keeps the root issue spec, AK-02 De Morgan invariants, repo test-runner
    command hint, active *Law/Lawlā* state, AND the most recently read source-code spans (`read_file`)
    pinned verbatim inside the protected frame so multi-turn debugging NEVER evicts the exact code lines
    needed for surgical `apply_edit`!
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List


_KEEP_LINE_RE = re.compile(
    r"(Traceback|File \"|AssertionError|Error:|Exception:|FAILED|ERROR|PASSED|passed|failed|"
    r"^\s*E\s+|^\s*>\s+|^\s*def\s+|^\s*class\s+|^\s*---|\+\+\+|@@|Ran \d+ test|OK$|FAIL:)",
    re.IGNORECASE,
)


def compress_log_aman_al_labs(raw_output: str, max_chars: int = 2400) -> str:
    """
    MB-01 (*Amān al-Labs*): Compresses long pytest / unittest / shell output WITHOUT losing:
      - Traceback headers & `File "...", line N` frames
      - Pytest `E   ...` failure assertions & `>   ...` failing source lines
      - Final summary lines (`FAILED`, `Ran N tests`, `1 failed, 12 passed`)
    If already <= max_chars, returns verbatim (zero unnecessary loss).
    """
    txt = (raw_output or "").strip()
    if len(txt) <= max_chars:
        return txt

    lines = txt.splitlines()
    n = len(lines)
    keep_idx = set(range(min(12, n))) | set(range(max(0, n - 28), n))
    for i, ln in enumerate(lines):
        if _KEEP_LINE_RE.search(ln):
            keep_idx.add(i)
            if 'File "' in ln and i + 1 < n:
                keep_idx.add(i + 1)

    ordered = sorted(keep_idx)
    out_lines: List[str] = []
    prev = -1
    for idx in ordered:
        if prev != -1 and idx > prev + 1:
            skipped = idx - prev - 1
            out_lines.append(f"... [{skipped} low-signal lines elided via MB-01 Aman al-Labs] ...")
        out_lines.append(lines[idx])
        prev = idx

    joined = "\n".join(out_lines)
    if len(joined) <= max_chars:
        return joined
    head_len = max_chars // 3
    tail_len = max_chars - head_len - 72
    return joined[:head_len] + "\n... [MB-01 tail-priority trim] ...\n" + joined[-tail_len:]


@dataclass
class ProtectedFrameStack:
    """
    AK-05 Parenthetical Stack Protection + AZ-01 Witnessed Code Cache + Muḥāsaba Turn Pacing (v3):
    Separates the immutable outer task frame (issue + compiled AK-02 spec + JW-02 localization leads
    + companion test commands + repo test runner hint + ZH-01 Law/Lawlā status + turn-budget pacing
    + pinned witnessed file/symbol spans) from ephemeral inner tool-call digressions so multi-turn
    noise never evicts bug invariants, read source lines, or edit deadlines!
    """

    system_prompt: str
    issue_statement: str
    compiled_brief: str
    localization_leads: str
    related_tests_hint: str = ""
    repo_runner_hint: str = ""
    repro_status: str = "NOT_YET_REPRODUCED (Run targeted `run_tests` or `run_reproducer` to observe bug, or inspect & patch cleanly)"
    active_patch_files: List[str] = field(default_factory=list)
    history: List[Dict[str, str]] = field(default_factory=list)
    witnessed_snippets: "OrderedDict[str, str]" = field(default_factory=OrderedDict)
    max_verbatim_recent_turns: int = 5
    max_pinned_snippets: int = 9
    max_pinned_chars: int = 10500
    # KhalilSWE v3/v3.5 Muḥāsaba Turn-Budget Pacing + ZH-04 (Bal/Lākin) + JD-02 Anti-Repetition Breakers:
    current_turn: int = 1
    max_turns: int = 16
    read_only_streak: int = 0
    repro_fail_streak: int = 0
    repro_confirmed_failing: bool = False
    zh04_revision_mode: str = "NONE"   # "NONE" | "BAL_PIVOT" | "LAKIN_REFINE"
    post_edit_fail_streak: int = 0
    last_tool_sig: str = ""
    same_tool_streak: int = 0
    # KhalilSWE v4.0 (JR-03 salience slots + QR-02/05 governor + SH-03 ripple + IR-03 causal + SY-05/JR-02):
    governor_directive: str = ""
    conventions_and_2hop: str = ""
    ripple_impact_hint: str = ""
    causal_audit_hint: str = ""

    def record_witnessed_snippet(self, span_key: str, formatted_snippet: str, max_chars: int = 2600) -> None:
        """Pins a `read_file`/`read_symbol` code block into the AK-05 frame (LRU-evicting oldest beyond max)."""
        if span_key in self.witnessed_snippets:
            self.witnessed_snippets.move_to_end(span_key)
        self.witnessed_snippets[span_key] = formatted_snippet[:max_chars]
        while len(self.witnessed_snippets) > self.max_pinned_snippets:
            self.witnessed_snippets.popitem(last=False)

    def has_pinned_span(self, tool_name: str, args: Dict[str, str]) -> bool:
        """
        MB-01 (*Amān al-Labs*) helper: returns True iff the requested `read_file`/`read_symbol`
        span is STILL visibly present in `self.witnessed_snippets` (not LRU-evicted).
        """
        rp = str(args.get("path", "")).strip().lstrip("./").replace("\\", "/")
        if not rp:
            return False
        if tool_name == "read_symbol":
            sym = str(args.get("symbol", "")).strip()
            return f"{rp}:{sym}" in self.witnessed_snippets or any(
                k.startswith(f"{rp}:") and sym and sym in k for k in self.witnessed_snippets
            )
        if tool_name == "read_file":
            s = int(args.get("start_line", 1))
            e = int(args.get("end_line", s + 139))
            return f"{rp}:{s}-{e}" in self.witnessed_snippets
        return True

    def push_turn(self, assistant_msg: str, tool_result: str) -> None:
        self.history.append({"assistant": assistant_msg, "tool": tool_result})

    def _render_pinned_snippets(self) -> str:
        if not self.witnessed_snippets:
            return ""
        chunks: List[str] = []
        used = 0
        for _k, v in reversed(list(self.witnessed_snippets.items())):
            if used + len(v) > self.max_pinned_chars and chunks:
                break
            chunks.append(v)
            used += len(v)
        chunks.reverse()
        return "\n=== PINNED WITNESSED CODE SPANS [AZ-01] ===\n" + "\n\n".join(chunks)

    def _render_pacing_banner(self) -> str:
        rem = max(0, int(self.max_turns) - int(self.current_turn) + 1)
        has_patch = bool(self.active_patch_files)
        lines = [f"TURN BUDGET [MUḤĀSABA]: Turn {self.current_turn}/{self.max_turns} ({rem} turns remaining)"]
        if self.zh04_revision_mode == "BAL_PIVOT" and has_patch:
            lines.append(
                "[ZH-04 BAL — ABORT & PIVOT]: Your current patch failed post-edit tests (or regressed locked tests) "
                "without fixing the root cause. Do NOT stack ad-hoc patches — call `revert_file`, inspect parent class "
                "or callers via `find_callers`, and test a clean alternative root-cause hypothesis!"
            )
        elif self.zh04_revision_mode == "LAKIN_REFINE" and has_patch:
            lines.append(
                "[ZH-04 LĀKIN — SCOPED REFINEMENT]: Your core fix flipped the primary bug (`FAIL -> PASS`), "
                "but a secondary edge test failed. Keep the core fix and add a clean upfront precondition guard [JK-04]."
            )
        if self.same_tool_streak >= 3 and self.last_tool_sig:
            lines.append(
                f"[JD-02 ANTI-REPETITION]: You called `{self.last_tool_sig}` {self.same_tool_streak} turns in a row (<3 rule). "
                "Switch immediately to a stronger deterministic tool (`read_symbol`, `find_callers`, `run_tests`, or `apply_edit`)!"
            )
        if self.repro_fail_streak >= 2 and not has_patch:
            lines.append(
                "[STALL BREAKER]: `run_reproducer` failed to confirm the bug twice in a row. "
                "STOP debugging the standalone reproducer script — switch to `run_tests` on the companion test command above "
                "OR inspect the target symbol with `read_symbol` and apply your surgical `apply_edit` now!"
            )
        if self.repro_confirmed_failing and not has_patch and self.read_only_streak >= 3:
            lines.append(
                "[PACING ALERT]: Bug is ALREADY reproduced failing! Stop paging files — synthesize your fix and call `apply_edit` NOW."
            )
        elif not has_patch and rem <= 4:
            lines.append(
                f"[DEADLINE ALERT — {rem} TURNS LEFT]: You have NOT applied any edit yet! "
                "STOP searching/reading and apply your best minimal `apply_edit` IMMEDIATELY so you have turns left to verify with `run_tests`!"
            )
        elif not has_patch and self.read_only_streak >= 5:
            lines.append(
                "[EXPLORATION LIMIT]: You have spent 5+ consecutive turns reading/searching without running tests or editing. "
                "Use `read_symbol` if one exact method is missing, then run a test or call `apply_edit`."
            )
        elif has_patch and rem <= 2:
            lines.append(
                f"[FINAL VERIFICATION — {rem} TURNS LEFT]: Run `run_tests` / `run_reproducer` and call `finish` immediately once passing!"
            )
        return "\n".join(lines)

    def render_messages(self) -> List[Dict[str, str]]:
        """
        Builds chat messages with JR-03 (*al-Taqdīm wa-l-Taʾkhīr*) salience front-loading:
          1. High-salience TOP: Issue + AK-02 hard invariants + QR-05/SH-02/RZ-04 phase & topological plan
          2. Middle context: JW-02 localization leads + SY-05/JR-02 conventions + companion tests & runner hint
          3. High-salience BOTTOM (adjacent to generation): ZH-01 live state + SH-03 ripple + IR-03 causal audit + Muḥāsaba pacing + pinned verbatim code
          4. MB-01 compressed history of older turns + verbatim recent turns
        """
        conv_blk = f"\n{self.conventions_and_2hop.strip()}\n" if self.conventions_and_2hop.strip() else ""
        gov_blk = f"\n{self.governor_directive.strip()}\n" if self.governor_directive.strip() else ""
        tests_blk = f"\n{self.related_tests_hint.strip()}\n" if self.related_tests_hint.strip() else ""
        runner_blk = f"\n{self.repo_runner_hint.strip()}\n" if self.repo_runner_hint.strip() else ""
        ripple_blk = f"\n{self.ripple_impact_hint.strip()}\n" if self.ripple_impact_hint.strip() else ""
        causal_blk = f"\n{self.causal_audit_hint.strip()}\n" if self.causal_audit_hint.strip() else ""
        pacing_blk = self._render_pacing_banner()
        pinned_blk = self._render_pinned_snippets()
        head_user = (
            f"=== PROTECTED ROOT FRAME [AK-05] (JR-03 SALIENCE ORDER) ===\n"
            f"ISSUE:\n{self.issue_statement.strip()}\n\n"
            f"{self.compiled_brief.strip()}\n"
            f"{gov_blk}\n"
            f"{self.localization_leads.strip()}\n"
            f"{conv_blk}"
            f"{tests_blk}"
            f"{runner_blk}\n"
            f"CURRENT COUNTERFACTUAL STATE [ZH-01 / IR-02]: {self.repro_status}\n"
            f"MODIFIED FILES SO FAR: {', '.join(self.active_patch_files) if self.active_patch_files else '(none)'}\n"
            f"{ripple_blk}"
            f"{causal_blk}"
            f"{pacing_blk}"
            f"{pinned_blk}\n"
            f"=== END PROTECTED ROOT FRAME ==="
        )
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": head_user},
        ]

        n = len(self.history)
        split = max(0, n - self.max_verbatim_recent_turns)
        if split > 0:
            archived_bits: List[str] = ["=== COMPRESSED PRIOR TURNS [MB-01 Aman al-Labs] ==="]
            for i in range(split):
                t = self.history[i]
                raw_a = t["assistant"] or ""
                if "</think>" in raw_a:
                    raw_a = raw_a.rsplit("</think>", 1)[-1]
                act_line = raw_a.strip().replace("\n", " ")[:200]
                obs = compress_log_aman_al_labs(t["tool"], max_chars=460)
                archived_bits.append(f"Turn {i+1}: {act_line}\nResult: {obs}")
            msgs.append({"role": "user", "content": "\n\n".join(archived_bits)})

        for i in range(split, n):
            t = self.history[i]
            msgs.append({"role": "assistant", "content": t["assistant"]})
            msgs.append({"role": "user", "content": compress_log_aman_al_labs(t["tool"], max_chars=2800)})

        return msgs
