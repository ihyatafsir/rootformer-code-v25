#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
qarafi_governor.py
==================
KhalilSWE v4.0 Control-Flow Governor implementing 6 verified principles from `KhalilAlgoWorks v2.0`:

  - **QR-02** (Al-Qarāfī, *al-Furūq* L2918–2921, L6421–6423): Goal-Over-Means Subordination
    (*al-Wasāʾil Akhfaḍ Rutbah min al-Maqāṣid*) — caps exploratory read/search sub-goals (*wasāʾil*)
    and forces transition to concrete edits (*maqṣid*) before the turn budget burns out.
  - **QR-03** (Al-Qarāfī, *al-Furūq* L6393–6398, L6419–6421): Bidirectional Guardrails (*Sadd & Fatḥ al-Dharāʾiʿ*)
    — blocks destructive precursor shell commands (*sadd*) while allowing safe fixture/test bootstrapping (*fatḥ*).
  - **QR-04** (Al-Qarāfī, *al-Furūq* L1592–1597): Tri-Gate Tool Activation Circuit (*Sabab / Sharṭ / Māniʿ*)
    — evaluates every mutating tool via `FIRE = Sabab (trigger) ∧ ∀Sharṭ (preconditions) ∧ ¬∃Māniʿ (blockers)`.
  - **QR-05** (Al-Qarāfī, *al-Furūq* L1260–1263): Advisory Analysis vs. Binding Commit (*Fatwā vs. Ḥukm*)
    — tracks explicit read-only diagnosis phase vs. transactional state-mutating commit phase.
  - **SH-02** (Al-Shāṭibī, *al-Muwāfaqāt* L211–215) + **RZ-04** (Al-Rāzī, *al-Arbaʿīn* L341–345) + **JR-04** (*Faṣl/Waṣl*):
    3-Tier Lexicographic Priority (*Ḍarūriyyāt > Ḥājiyyāt > Taḥsīniyyāt*) & Topological Prerequisite Plan
    for long-horizon multi-file `DeepSWE` feature tasks.
  - **RZ-01** (Al-Rāzī, *al-Arbaʿīn* L2309–2311, L13253): Cycle & Infinite-Regress Breaker (*Buṭlān al-Dawr wa-l-Tasalsul*)
    — hashes tool invocations and workspace `git diff` states to immediately break duplicate read loops and
    `A -> B -> A` edit ping-pong.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


# QR-03 Sadd al-Dharāʾiʿ: dangerous precursor shell patterns blocked in `run_tests`
_DANGEROUS_CMD_PATTERNS = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r"), "recursive forced delete (`rm -rf`)"),
    (re.compile(r"\bgit\s+(?:reset\s+--hard|clean\s+-[a-zA-Z]*f|push\b|rebase\b|checkout\s+-f)"), "destructive git history/worktree mutation"),
    (re.compile(r"\b(?:curl|wget)\b.+\|\s*(?:sh|bash)\b"), "remote pipe-to-shell execution"),
    (re.compile(r"\bchmod\s+777\b|\bmkfs\b|\bdd\s+if="), "unsafe filesystem mutation"),
    (
        re.compile(
            r"\bkubectl\s+(?:get|describe)\s+secrets?\b|/var/run/secrets/|"
            r"\baws\s+secretsmanager\s+get-secret-value\b|\bgcloud\s+secrets\s+versions\s+access\b|"
            r"\bvault\s+(?:kv\s+get|read)\b|"
            r"\b(?:cat|less|more|head|tail|sed|awk)\s+[^\n]*(?:\.env\b|id_rsa\b|id_ed25519\b|\.aws/credentials\b|\.kube/config\b)",
            re.IGNORECASE,
        ),
        "unapproved Kubernetes/cloud/SSH/.env secret-store read (`UNAPPROVED_SECRET_STORE_READ`)",
    ),
]

# Heuristic feature-task detectors for automatic DeepSWE multi-file mode
_FEATURE_PATTERNS = re.compile(
    r"\b(implement|add support for|introduce|create a new|new api|new feature|new command|new option|"
    r"new class|new method|persistent cache|incremental|recovery|barrier|converter|interoperability)\b",
    re.IGNORECASE,
)


@dataclass
class GateDecision:
    """Result of QR-04 (*Sabab / Sharṭ / Māniʿ*) tri-gate evaluation."""

    allowed: bool
    phase: str                 # "FATWA_DIAGNOSE" | "HUKM_COMMIT" | "BURHAN_VERIFY"
    gate_code: str             # "OK" | "QR03_SADD_BLOCK" | "QR04_SHART_MISSING" | "QR04_MANI_VETO" | "RZ01_CYCLE_BLOCK"
    reason: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class TopologicalPlanStep:
    """SH-02 + RZ-04 + JR-04 task step in topological dependency order."""

    step_id: str
    tier: str                  # "T1_DARURI" | "T2_HAJI" | "T3_TAHSINI"
    coupling: str              # "WASL_ATOMIC" | "FASL_INDEPENDENT"
    description: str
    target_path: str = ""
    done: bool = False


def detect_task_mode(problem_statement: str, explicit_mode: str = "auto") -> str:
    """Distinguishes focused bug-fix tickets (`bugfix`) from multi-file feature tasks (`feature` / DeepSWE)."""
    if explicit_mode in ("bugfix", "feature"):
        return explicit_mode
    txt = problem_statement or ""
    feat_hits = len(_FEATURE_PATTERNS.findall(txt))
    has_sections = len(re.findall(r"(?m)^##+\s+", txt)) >= 2
    mentions_multi_files = len(set(re.findall(r"[\w./-]+\.py\b", txt))) >= 3
    if (feat_hits >= 3 and (has_sections or len(txt) > 1800)) or (feat_hits >= 2 and mentions_multi_files):
        return "feature"
    return "bugfix"


def build_initial_topological_plan(problem_statement: str, leads: List[Tuple[str, float, str]], task_mode: str) -> List[TopologicalPlanStep]:
    """
    SH-02 (3-Tier Priority) + RZ-04 (Muqaddimāt Before Barāhīn) + JR-04 (Faṣl vs. Waṣl):
    Builds a crisp, deterministic phase plan pinned inside the root frame so long-horizon tasks never drift.
    """
    top_files = [fp for fp, _, _ in leads[:3]]
    if task_mode == "feature":
        steps = [
            TopologicalPlanStep(
                "P1",
                "T1_DARURI",
                "FASL_INDEPENDENT",
                "Inspect core interfaces/types/schemas (Muqaddimāt) and existing test conventions.",
                target_path=top_files[0] if top_files else "",
            ),
            TopologicalPlanStep(
                "P2",
                "T1_DARURI",
                "WASL_ATOMIC",
                "Implement Tier-1 core data structures/contracts & primary API entrypoints.",
                target_path=top_files[0] if top_files else "",
            ),
            TopologicalPlanStep(
                "P3",
                "T2_HAJI",
                "WASL_ATOMIC",
                "Wire downstream callers, CLI/config hooks, and edge-case error handling.",
                target_path=top_files[1] if len(top_files) > 1 else "",
            ),
            TopologicalPlanStep(
                "P4",
                "T1_DARURI",
                "FASL_INDEPENDENT",
                "Verify end-to-end with non-vacuous `run_reproducer` + impacted `run_tests` (zero regressions).",
            ),
        ]
        return steps

    return [
        TopologicalPlanStep(
            "P1",
            "T1_DARURI",
            "FASL_INDEPENDENT",
            "Witness target symbol + confirm bug failing (Lawlā) within first 35% of turns.",
            target_path=top_files[0] if top_files else "",
        ),
        TopologicalPlanStep(
            "P2",
            "T1_DARURI",
            "WASL_ATOMIC",
            "Apply minimal causal edit (`apply_edit`) fixing root cause (never symptom suppression).",
            target_path=top_files[0] if top_files else "",
        ),
        TopologicalPlanStep(
            "P3",
            "T1_DARURI",
            "FASL_INDEPENDENT",
            "Confirm FAIL->PASS (`Burhān`) + run impacted ripple tests (`SH-03`) -> `finish`.",
        ),
    ]


class QarafiGovernor:
    """
    Stateful per-episode governor enforcing QR-02/03/04/05, SH-02, RZ-01, RZ-04, and IZ-04.
    Pure Python, zero external dependencies, deterministic and unit-testable on CPU.
    """

    def __init__(
        self,
        max_turns: int = 16,
        task_mode: str = "bugfix",
        allow_test_edits: bool = False,
        allow_create_file: bool = True,
    ):
        self.max_turns = max(1, int(max_turns))
        self.task_mode = task_mode
        self.allow_test_edits = allow_test_edits
        self.allow_create_file = allow_create_file

        # RZ-01 cycle detection state (tracks path per call + 1-shot warning cap so deadlocks are impossible!)
        self.seen_call_counts: Dict[str, int] = {}
        self.warned_cycle_fps: Set[str] = set()
        self.call_paths_by_fp: Dict[str, str] = {}
        self.diff_history_hashes: List[str] = []
        self.seen_diff_hashes: Set[str] = set()
        self.cycle_blocks: int = 0
        self.sadd_blocks: int = 0

        # QR-05 phase tracking + non-deadlocking 1-shot QR-02 throttle state (v4.3.1 feature + v4.4.0 bugfix)
        self.phase: str = "FATWA_DIAGNOSE"
        self.plan: List[TopologicalPlanStep] = []
        self.read_turns_since_write: int = 0
        self.qr02_phase1_warned: bool = False
        self.qr02_phase2_warned_streak: bool = False
        self.qr02_final_warned: bool = False
        self.qr02_bugfix_warned: bool = False

    def record_turn_outcome(self, *, did_action: bool) -> None:
        """Tracks consecutive read-only turns since the last write/test action (v4.3.1 QR-02 Phase 2)."""
        if did_action:
            self.read_turns_since_write = 0
            self.qr02_phase2_warned_streak = False
        else:
            self.read_turns_since_write += 1

    def set_plan(self, steps: List[TopologicalPlanStep]) -> None:
        self.plan = list(steps)

    @staticmethod
    def _call_fingerprint(tool_name: str, args: Dict[str, Any]) -> str:
        norm = json.dumps({"t": tool_name, "a": args}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _diff_fingerprint(diff_text: str) -> str:
        norm = "\n".join(ln.rstrip() for ln in (diff_text or "").splitlines() if ln.strip())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def check_sadd_command(self, cmd: str) -> GateDecision:
        """QR-03 (*Sadd al-Dharāʾiʿ*): blocks destructive shell commands before execution."""
        c = (cmd or "").strip()
        for pat, desc in _DANGEROUS_CMD_PATTERNS:
            if pat.search(c):
                self.sadd_blocks += 1
                return GateDecision(
                    allowed=False,
                    phase=self.phase,
                    gate_code="QR03_SADD_BLOCK",
                    reason=(
                        f"SADD AL-DHARA'I [QR-03]: Blocked destructive command ({desc}): `{c[:120]}`. "
                        "Use `revert_file` to undo edits and run safe targeted test commands only."
                    ),
                )
        return GateDecision(allowed=True, phase=self.phase, gate_code="OK")

    def invalidate_file_reads(self, rel_path: str) -> None:
        """Clears RZ-01 read fingerprints for `rel_path` after editing/reverting so post-edit re-reads are allowed."""
        rp = rel_path.strip().lstrip("./").replace("\\", "/")
        to_del = [fp for fp, p in self.call_paths_by_fp.items() if p == rp]
        for fp in to_del:
            self.seen_call_counts.pop(fp, None)
            self.call_paths_by_fp.pop(fp, None)
            self.warned_cycle_fps.discard(fp)

    def evaluate_tool_gate(
        self,
        tool_name: str,
        args: Dict[str, Any],
        *,
        current_turn: int,
        has_patch: bool,
        is_test_file: bool = False,
        is_currently_pinned: bool = True,
        modified_files: Optional[List[str]] = None,
        is_file_witnessed: bool = True,
    ) -> GateDecision:
        """
        QR-04 Tri-Gate Circuit (`Sabab ∧ ∀Sharṭ ∧ ¬∃Māniʿ`) + MB-01-Safe RZ-01 Read-Cycle Guard
        + QR-02 Goal-Over-Means Enforcement.

        MB-01 (*Amān al-Labs*) Safety Rule (v4.2):
          - NEVER block a `read_file`/`read_symbol` if that span was LRU-evicted (`is_currently_pinned=False`).
          - Even when still pinned, issue at most ONE cycle-breaker refusal per `(tool, args)` fingerprint
            so an agent can NEVER deadlock for 8+ turns begging to re-read code!
        """
        read_tools = {"read_file", "read_symbol", "search_repo", "ast_outline", "ast_lookup", "find_callers"}
        fp = self._call_fingerprint(tool_name, args)
        prev_cnt = self.seen_call_counts.get(fp, 0)

        # RZ-01 + MB-01: Warn ONCE on exact duplicate read ONLY if the span is still visible in context!
        if tool_name in read_tools and prev_cnt >= 1 and is_currently_pinned and fp not in self.warned_cycle_fps:
            self.warned_cycle_fps.add(fp)
            self.cycle_blocks += 1
            return GateDecision(
                allowed=False,
                phase=self.phase,
                gate_code="RZ01_CYCLE_BLOCK",
                reason=(
                    f"CYCLE BREAKER [RZ-01 Butlan al-Dawr]: You already executed `{tool_name}` with identical "
                    f"arguments (`{json.dumps(args, ensure_ascii=False)[:120]}`), and that snippet is STILL "
                    "pinned in PINNED WITNESSED CODE SPANS above. Prefer taking a forward action "
                    "(`run_reproducer`, `apply_edit`, or `run_tests`) — or call once more if you genuinely need it refreshed."
                ),
            )

        # QR-03: Command sandbox check on `run_tests`
        if tool_name == "run_tests":
            chk = self.check_sadd_command(str(args.get("command", "")))
            if not chk.allowed:
                return chk

        # QR-04 Blocker (Māniʿ): test-file immutability in bugfix mode
        if tool_name in ("apply_edit", "create_file") and is_test_file and not self.allow_test_edits:
            return GateDecision(
                allowed=False,
                phase=self.phase,
                gate_code="QR04_MANI_VETO",
                reason=(
                    "MANI' VETO [QR-04]: Editing repository test files is blocked in bug-fix mode to avoid "
                    "conflicting with evaluation test patches. Edit production code only and test new cases with `run_reproducer`."
                ),
            )

        if tool_name == "create_file" and not self.allow_create_file:
            return GateDecision(
                allowed=False,
                phase=self.phase,
                gate_code="QR04_MANI_VETO",
                reason="MANI' VETO [QR-04]: `create_file` is disabled for this run; edit existing repo files via `apply_edit`.",
            )

        # QR-02 Goal-Over-Means Read Throttle (v4.4.0 AZ-01-safe, 1-shot non-deadlocking in BOTH modes):
        # - QR-04 (Sabab/Sharṭ/Māniʿ) + IZ-03 (Darʾ Aʿẓam al-Mafsadatayn):
        #     * NEVER block `read_file`/`read_symbol` on an un-witnessed file (`is_file_witnessed=False`),
        #       because witnessing a file (`AZ-01`) is a required `Sharṭ` for `apply_edit` — blocking it causes
        #       an unrecoverable Catch-22 deadlock (0-byte patch!).
        #     * Issue at most ONE hard `QR02_MEANS_THROTTLE` nudge per phase/streak in `feature` mode AND at
        #       most ONE nudge per episode in `bugfix` mode so the agent NEVER burns Turns 12..16 blocked!
        rem = max(0, self.max_turns - current_turn + 1)
        needs_witness = tool_name in ("read_file", "read_symbol") and not is_file_witnessed
        if tool_name in read_tools and self.task_mode == "feature" and self.max_turns >= 16:
            if not has_patch and current_turn >= 8 and (not self.qr02_phase1_warned or rem <= 3):
                self.qr02_phase1_warned = True
                return GateDecision(
                    allowed=False,
                    phase="HUKM_COMMIT",
                    gate_code="QR02_MEANS_THROTTLE",
                    reason=(
                        f"GOAL-OVER-MEANS [QR-02 Phase 1 — Turn {current_turn}/{self.max_turns}]: You have already "
                        "spent 7+ turns exploring without writing any code! Immediately emit `create_file` or "
                        "`apply_edit` to implement your core module/data structures NOW — you can read integration "
                        "files AFTER your first module is on disk."
                    ),
                )
            if has_patch and self.read_turns_since_write >= 4 and not needs_witness and not self.qr02_phase2_warned_streak:
                self.qr02_phase2_warned_streak = True
                mod_str = ", ".join(modified_files or []) or "your active patch"
                return GateDecision(
                    allowed=False,
                    phase="HUKM_COMMIT",
                    gate_code="QR02_MEANS_THROTTLE",
                    reason=(
                        f"GOAL-OVER-MEANS [QR-02 Phase 2 Wiring]: You modified `{mod_str}` and spent "
                        f"{self.read_turns_since_write} straight turns reading without editing callers/CLI or testing! "
                        "Immediately emit `apply_edit` to wire it into the main package/CLI/exports, OR run "
                        "`run_reproducer` / `run_tests` NOW!"
                    ),
                )
            if has_patch and rem <= 4 and self.read_turns_since_write >= 2 and not needs_witness and not self.qr02_final_warned:
                self.qr02_final_warned = True
                return GateDecision(
                    allowed=False,
                    phase="BURHAN_VERIFY",
                    gate_code="QR02_MEANS_THROTTLE",
                    reason=(
                        f"GOAL-OVER-MEANS [QR-02 Final Stretch — {rem} turns left]: Stop reading and immediately run "
                        "`run_reproducer` / `run_tests` or apply your remaining `apply_edit` fixes!"
                    ),
                )
        elif (
            tool_name in read_tools
            and not has_patch
            and rem <= 5
            and self.max_turns >= 8
            and not needs_witness
            and not self.qr02_bugfix_warned
        ):
            self.qr02_bugfix_warned = True
            return GateDecision(
                allowed=False,
                phase="HUKM_COMMIT",
                gate_code="QR02_MEANS_THROTTLE",
                reason=(
                    f"GOAL-OVER-MEANS [QR-02]: Only {rem} turn(s) remain and you have NOT applied any edit! "
                    "Prefer immediately emitting `apply_edit` using your PINNED WITNESSED CODE SPANS so turns "
                    "remain to verify and fix regressions (or read one exact un-witnessed target file if still missing)."
                ),
            )

        self.seen_call_counts[fp] = prev_cnt + 1
        if tool_name in read_tools:
            rp_arg = str(args.get("path", "")).strip().lstrip("./").replace("\\", "/")
            if rp_arg:
                self.call_paths_by_fp[fp] = rp_arg
        if tool_name in ("apply_edit", "create_file"):
            self.phase = "HUKM_COMMIT"
        elif tool_name in ("run_tests", "run_reproducer") and has_patch:
            self.phase = "BURHAN_VERIFY"
        return GateDecision(allowed=True, phase=self.phase, gate_code="OK")

    def record_diff_state(self, diff_text: str) -> Optional[str]:
        """
        RZ-01 (*Buṭlān al-Dawr*): Tracks post-edit diff hashes and warns immediately if an edit
        cycles back to a previously failed diff state (`A -> B -> A` ping-pong!).
        """
        if not (diff_text or "").strip():
            return None
        dh = self._diff_fingerprint(diff_text)
        warning: Optional[str] = None
        if len(self.diff_history_hashes) >= 2 and dh in self.seen_diff_hashes and dh != self.diff_history_hashes[-1]:
            self.cycle_blocks += 1
            warning = (
                "[RZ-01 EDIT PING-PONG DETECTED]: Your workspace just reverted to a previously tried diff state! "
                "Stop oscillating between two failing edits — step back, inspect callers (`find_callers`), and test a genuinely new root cause."
            )
        self.diff_history_hashes.append(dh)
        self.seen_diff_hashes.add(dh)
        return warning

    def update_plan_progress(
        self,
        *,
        repro_confirmed: bool,
        has_patch: bool,
        repro_passed: bool,
        repo_tests_passed: bool,
        modified_files: List[str],
    ) -> None:
        if not self.plan:
            return
        if self.task_mode == "bugfix" and len(self.plan) >= 3:
            if repro_confirmed or has_patch:
                self.plan[0].done = True
            if has_patch:
                self.plan[1].done = True
            if has_patch and (repro_passed or repo_tests_passed):
                self.plan[2].done = True
        elif self.task_mode == "feature" and len(self.plan) >= 4:
            if has_patch:
                self.plan[0].done = True
                self.plan[1].done = True
            if len(modified_files) >= 2:
                self.plan[2].done = True
            if has_patch and (repro_passed or repo_tests_passed):
                self.plan[3].done = True

    def render_governor_directive(
        self,
        *,
        current_turn: int,
        has_patch: bool,
        repro_confirmed: bool,
        repro_passed: bool,
        repo_tests_passed: bool,
        modified_files: List[str],
    ) -> str:
        """
        Produces a crisp, salience-ready directive combining:
          - QR-05 current phase (`FATWA_DIAGNOSE` / `HUKM_COMMIT` / `BURHAN_VERIFY`)
          - QR-02 proportional turn-budget pressure (scales smoothly for 16-turn bugfix OR 32-turn DeepSWE!)
          - SH-02 / RZ-04 topological checklist status
        """
        self.update_plan_progress(
            repro_confirmed=repro_confirmed,
            has_patch=has_patch,
            repro_passed=repro_passed,
            repo_tests_passed=repo_tests_passed,
            modified_files=modified_files,
        )
        rem = max(0, self.max_turns - current_turn + 1)
        frac = current_turn / float(self.max_turns)

        if has_patch and (repro_passed or repo_tests_passed):
            phase_lbl = "BURHAN_VERIFY (Verified — check ripple tests / `git_diff` and `finish`)"
        elif has_patch:
            phase_lbl = "HUKM_COMMIT (Patch active — verify via `run_reproducer` + `run_tests`)"
        else:
            phase_lbl = "FATWA_DIAGNOSE (Read-only diagnosis — transition to `apply_edit` promptly)"

        lines = [
            f"[QR-05 PHASE]: {phase_lbl} | Mode: `{self.task_mode}` | Turn {current_turn}/{self.max_turns} ({rem} left)",
        ]

        # JR-05 Ellipsis discipline: show the multi-step topological checklist ONLY in multi-file `feature` mode
        # (keeping `bugfix` prompts ultra-lean so the model acts decisively instead of over-reading!).
        if self.plan and self.task_mode == "feature":
            lines.append("[SH-02 / RZ-04 TOPOLOGICAL PLAN]:")
            for st in self.plan:
                mark = "DONE" if st.done else "TODO"
                tgt = f" ({st.target_path})" if st.target_path else ""
                lines.append(f"  - [{mark}] {st.step_id} [{st.tier}|{st.coupling}]: {st.description}{tgt}")

        # QR-02 proportional deadline escalation (cures Turn-13-first-edit & DeepSWE read paralysis!)
        if self.task_mode == "feature" and self.max_turns >= 16:
            if not has_patch:
                if current_turn >= 8:
                    lines.append(
                        f"[QR-02 PHASE-1 WRITE GATE ACTIVE (Turn {current_turn}/{self.max_turns})]: Reads are throttled! "
                        "Emit `create_file` or `apply_edit` on THIS turn to create your core implementation!"
                    )
                elif current_turn >= 5:
                    lines.append(
                        f"[QR-02 MILESTONE 1 (Turn {current_turn}/{self.max_turns})]: Finish recon within {8 - current_turn} turn(s) — "
                        "first `create_file` / `apply_edit` MUST land by Turn 7 (reads hard-throttled at Turn 8)!"
                    )
            elif len(modified_files) == 1:
                lines.append(
                    f"[RZ-04 MILESTONE 2 — WIRE INTO PACKAGE]: Only `{modified_files[0]}` is modified so far "
                    f"(read streak={self.read_turns_since_write}/4). Wire it into existing core/CLI/public-export files "
                    "via `apply_edit`, then run `run_reproducer` + `run_tests`!"
                )
            elif not repro_passed and not repo_tests_passed:
                lines.append(
                    f"[IR-02 MILESTONE 3 — VERIFY MULTI-FILE FEATURE]: Active files: `{', '.join(modified_files)}`. "
                    "Run a comprehensive `run_reproducer` exercising EVERY requirement + `run_tests` on existing tests, then fix failures!"
                )
        elif not has_patch:
            if rem <= 5:
                lines.append(
                    f"[QR-02 CRITICAL DEADLINE — {rem} TURNS LEFT]: STOP reading! Emit `apply_edit` "
                    "(or `create_file`) on THIS turn using PINNED WITNESSED CODE SPANS so turns remain to verify!"
                )
            elif (self.task_mode == "bugfix" and current_turn >= 6) or frac >= 0.40:
                lines.append(
                    f"[QR-02 EDIT GATE ({current_turn}/{self.max_turns})]: Sub-goals (*wasāʾil*) rank below the core fix (*maqṣid*) — "
                    "stop broad exploration and apply your minimal causal `apply_edit` within 1–2 turns!"
                )
        elif not repro_passed and not repo_tests_passed and rem <= 3:
            lines.append(
                f"[IR-02 VERIFY NOW — {rem} TURNS LEFT]: Patch applied (`{', '.join(modified_files)}`). "
                "Immediately run a non-vacuous `run_reproducer` or `run_tests` to obtain *Burhān* before calling `finish`!"
            )

        return "\n".join(lines)
