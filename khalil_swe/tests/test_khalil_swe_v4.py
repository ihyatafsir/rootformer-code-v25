#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive CPU unit + multi-turn simulation tests for KhalilSWE v4.0."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import pytest

from khalil_swe import __version__
from khalil_swe.khalil_swe_agent import KhalilSWEAgent
from khalil_swe.polarity_arbiter import (
    CandidatePatch,
    arbitrate_candidates_gh06,
    build_rz02_differential_probe_prompt,
    execute_rz02_differential_probe_on_repo,
)
from khalil_swe.qarafi_governor import (
    QarafiGovernor,
    build_initial_topological_plan,
    detect_task_mode,
)
from khalil_swe.rushd_auditor import (
    audit_patch_causality_ir03,
    audit_reproducer_ir04,
    compute_ripple_impact_sh03,
    detect_homonym_collisions_ir01,
    evaluate_burhan_tier_ir02,
    extract_two_hop_requirements_jr02,
    mine_repo_conventions_sy05,
)


def _init_mini_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mini_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "other").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '-q'\n", encoding="utf-8")
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "calc.py").write_text(
        "class Engine:\n"
        "    def divide(self, a: float, b: float) -> float:\n"
        "        return a / b\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "caller.py").write_text(
        "from pkg.calc import Engine\n\n"
        "def ratio(x: float, y: float) -> float:\n"
        "    return Engine().divide(x, y)\n",
        encoding="utf-8",
    )
    # Homonym `Engine` in another module to test IR-01
    (repo / "other" / "alt.py").write_text(
        "class Engine:\n"
        "    def start(self) -> str:\n"
        "        return 'ok'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from pkg.calc import Engine\n"
        "from pkg.caller import ratio\n\n"
        "def test_basic():\n"
        "    assert Engine().divide(6, 2) == 3.0\n"
        "    assert ratio(10, 2) == 5.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=str(repo), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)
    return repo


def test_version_is_v4():
    assert __version__.startswith("4.")


def test_ir04_blocks_vacuous_and_swallowing_reproducers():
    # Vacuous print-only script (no assert/raise)
    r1 = audit_reproducer_ir04("x = 1 + 1\nprint(x)\n")
    assert r1.is_vacuous

    # Tautological `assert True`
    r2 = audit_reproducer_ir04("assert True\n")
    assert r2.is_vacuous

    # Swallowing `except: pass` with no assert
    r3 = audit_reproducer_ir04("try:\n    1 / 0\nexcept Exception:\n    pass\n")
    assert r3.is_vacuous

    # Genuine reproducer with real assertion passes cleanly
    r4 = audit_reproducer_ir04("from pkg.calc import Engine\nassert Engine().divide(4, 2) == 2.0\n")
    assert not r4.is_vacuous


def test_ir03_detects_symptom_suppression_diffs():
    bad_diff = (
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -1,3 +1,7 @@\n"
        " class Engine:\n"
        "     def divide(self, a, b):\n"
        "+        try:\n"
        "+            return a / b\n"
        "+        except Exception:\n"
        "+            pass\n"
    )
    rep = audit_patch_causality_ir03(bad_diff)
    assert not rep.is_clean and rep.score_penalty >= 3

    good_diff = (
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -1,3 +1,5 @@\n"
        " class Engine:\n"
        "     def divide(self, a, b):\n"
        "+        if b == 0:\n"
        "+            raise ValueError('denominator must be non-zero')\n"
        "         return a / b\n"
    )
    rep2 = audit_patch_causality_ir03(good_diff)
    assert rep2.is_clean


def test_qr03_sadd_qr02_throttle_and_rz01_cycle_breaker():
    gov = QarafiGovernor(max_turns=10, task_mode="bugfix")

    # QR-03 blocks destructive rm -rf and git reset --hard
    d1 = gov.evaluate_tool_gate("run_tests", {"command": "rm -rf /tmp/foo"}, current_turn=1, has_patch=False)
    assert not d1.allowed and d1.gate_code == "QR03_SADD_BLOCK"
    d2 = gov.evaluate_tool_gate("run_tests", {"command": "git reset --hard HEAD"}, current_turn=1, has_patch=False)
    assert not d2.allowed and d2.gate_code == "QR03_SADD_BLOCK"

    # RZ-01 blocks exact duplicate read call on 2nd attempt
    a1 = gov.evaluate_tool_gate("read_symbol", {"path": "pkg/calc.py", "symbol": "Engine.divide"}, current_turn=1, has_patch=False)
    assert a1.allowed
    a2 = gov.evaluate_tool_gate("read_symbol", {"path": "pkg/calc.py", "symbol": "Engine.divide"}, current_turn=2, has_patch=False)
    assert not a2.allowed and a2.gate_code == "RZ01_CYCLE_BLOCK"

    # QR-02 throttles exploratory reads in bugfix mode once <= 5 turns remain with zero patch
    a3 = gov.evaluate_tool_gate("search_repo", {"pattern": "Engine"}, current_turn=6, has_patch=False)
    assert not a3.allowed and a3.gate_code == "QR02_MEANS_THROTTLE"

    # RZ-01 post-edit read cache invalidation allows re-reading a modified file!
    gov.invalidate_file_reads("pkg/calc.py")
    a4 = gov.evaluate_tool_gate("read_symbol", {"path": "pkg/calc.py", "symbol": "Engine.divide"}, current_turn=3, has_patch=True)
    assert a4.allowed

    # RZ-01 detects A -> B -> A diff ping-pong
    assert gov.record_diff_state("+ return 1\n") is None
    assert gov.record_diff_state("+ return 2\n") is None
    ping = gov.record_diff_state("+ return 1\n")
    assert ping is not None and "PING-PONG" in ping


def test_rz02_and_ir03_arbitration():
    # Equal execution tier: IR-03 causal purity beats symptom `except: pass`
    c_bad = CandidatePatch(
        candidate_id="symptomatic",
        diff="+++ b/pkg/calc.py\n+try:\n+    return a / b\n+except:\n+    pass\n",
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
        repo_tests_passed=True,
    )
    c_clean = CandidatePatch(
        candidate_id="causal",
        diff="+++ b/pkg/calc.py\n+if b == 0:\n+    raise ValueError('zero')\n",
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
        repo_tests_passed=True,
    )
    winner = arbitrate_candidates_gh06([c_bad, c_clean], issue="divide by zero")
    assert winner is not None and winner.candidate_id == "causal"

    # Equal clean candidates: RZ-02 differential probe decides without arbitrary tie-break
    c_a = CandidatePatch(candidate_id="cand_a", diff="+++ b/a.py\n+x = 1\n", repro_confirmed_failing_before=True, repro_passed_after=True)
    c_b = CandidatePatch(candidate_id="cand_b", diff="+++ b/a.py\n+x = 2\n+y = 3\n", repro_confirmed_failing_before=True, repro_passed_after=True)
    prompt = build_rz02_differential_probe_prompt("must return 2", c_a, c_b)
    assert "RZ-02" in prompt and "cand_a" in prompt and "cand_b" in prompt
    win2 = arbitrate_candidates_gh06([c_a, c_b], rz02_diff_probe_fn=lambda pa, pb: pb.candidate_id)
    assert win2 is not None and win2.candidate_id == "cand_b" and win2.rz02_probe_passed is True


def test_end_to_end_v4_bugfix_simulation(tmp_path: Path):
    """Simulates a full multi-turn bug-fix episode exercising IR-01, IR-04, RZ-01, SH-03, IR-02, SY-05, JR-02."""
    repo = _init_mini_git_repo(tmp_path)
    issue = (
        "Bug in `Engine.divide` in `pkg/calc.py`: dividing by zero raises ZeroDivisionError instead of "
        "raising ValueError with a clear message. Preserve backwards compatibility for non-zero inputs."
    )

    scripted_turns = [
        # Turn 1: Lookup homonym `Engine` (triggers IR-01 homonym alert!) + read_symbol
        '```tool\n[{"tool": "ast_lookup", "args": {"symbol": "Engine"}}, {"tool": "read_symbol", "args": {"path": "pkg/calc.py", "symbol": "Engine.divide"}}]\n```',
        # Turn 2: Try exact duplicate read (blocked by RZ-01!)
        '```tool\n{"tool": "read_symbol", "args": {"path": "pkg/calc.py", "symbol": "Engine.divide"}}\n```',
        # Turn 3: Pre-edit exploratory print probe is ALLOWED cleanly in v4.1 (zero wasted turns!)
        '```tool\n{"tool": "run_reproducer", "args": {"code": "print(123)"}}\n```',
        # Turn 4: Real failing reproducer (ZH-01 Lawla confirmed!)
        '```tool\n{"tool": "run_reproducer", "args": {"code": "from pkg.calc import Engine\\ntry:\\n    Engine().divide(1, 0)\\n    assert False, \'expected ValueError\'\\nexcept ValueError:\\n    pass\\n"}}\n```',
        # Turn 5: Clean causal patch (triggers SH-03 ripple impact identifying pkg/caller.py & tests/test_calc.py!)
        '```tool\n{"tool": "apply_edit", "args": {"path": "pkg/calc.py", "old_text": "    def divide(self, a: float, b: float) -> float:\\n        return a / b", "new_text": "    def divide(self, a: float, b: float) -> float:\\n        if b == 0:\\n            raise ValueError(\'denominator cannot be zero\')\\n        return a / b"}}\n```',
        # Turn 6: Post-edit vacuous reproducer IS strictly blocked by IR-04!
        '```tool\n{"tool": "run_reproducer", "args": {"code": "print(\'looks good\')"}}\n```',
        # Turn 7: Re-run genuine reproducer -> PASS (Law confirmed!)
        '```tool\n{"tool": "run_reproducer", "args": {"code": "from pkg.calc import Engine\\nassert Engine().divide(6, 2) == 3.0\\ntry:\\n    Engine().divide(1, 0)\\n    assert False\\nexcept ValueError:\\n    pass\\n"}}\n```',
        # Turn 8: Run impacted sibling tests
        '```tool\n{"tool": "run_tests", "args": {"command": "python3 -m pytest -q tests/test_calc.py"}}\n```',
        # Turn 9: Finish cleanly!
        '```tool\n{"tool": "finish", "args": {"summary": "Guarded zero denominator with ValueError and verified callers + tests."}}\n```',
    ]
    idx = {"i": 0}
    seen_prompts: List[str] = []

    def fake_chat(msgs: List[Dict[str, str]]) -> str:
        seen_prompts.append(msgs[1]["content"])
        i = idx["i"]
        idx["i"] += 1
        return scripted_turns[i] if i < len(scripted_turns) else '```tool\n{"tool": "finish", "args": {"summary": "done"}}\n```'

    agent = KhalilSWEAgent(repo, fake_chat, mode="khalil_swe", max_turns=12, enable_v4=True)
    res = agent.run(issue)

    assert res.finished_cleanly
    assert res.repro_confirmed_failing
    assert res.repro_passed_after
    assert res.repo_tests_passed
    assert res.burhan_tier == "BURHAN_FULL"
    assert res.cycle_blocks >= 1          # RZ-01 blocked duplicate read on Turn 2
    assert res.sophism_blocks == 1        # IR-04 allowed Turn 3 pre-edit probe, blocked Turn 6 post-edit vacuous repro!
    assert "raise ValueError" in res.diff
    # JR-05 v4.1 lean bugfix frame: includes QR-05 phase, omits multi-file feature bloat!
    assert "[QR-05 PHASE]" in seen_prompts[0]
    assert "[SH-02 / RZ-04 TOPOLOGICAL PLAN]" not in seen_prompts[0]
    assert "IR-01 HOMONYM ALERT" in res.trace[0]["obs_preview"] or any("IR-01" in str(t) for t in res.trace)
    assert any("SH-03 MA'ALAT RIPPLE" in p for p in seen_prompts)


def test_v41_dead_helper_and_span_aware_js05(tmp_path: Path):
    """Tests IR-03 dead private helper detector + span-aware JS-05 (allows disjoint hunks, blocks overlapping)."""
    dead_diff = "+++ b/pkg/calc.py\n+def _helper(x):\n+    return x + 1\n"
    rep_dead = audit_patch_causality_ir03(dead_diff)
    assert not rep_dead.is_clean and any("DEAD HELPER" in w for w in rep_dead.warnings)

    wired_diff = "+++ b/pkg/calc.py\n+def _helper(x):\n+    return x + 1\n+val = _helper(3)\n"
    assert audit_patch_causality_ir03(wired_diff).is_clean

    # Span-aware JS-05: 2 edits > 10 lines apart in the same file succeed; overlapping edit blocks!
    repo = _init_mini_git_repo(tmp_path)
    long_src = "\n".join([f"X_{i} = {i}" for i in range(1, 35)]) + "\n"
    (repo / "pkg" / "longmod.py").write_text(long_src, encoding="utf-8")
    subprocess.run(["git", "add", "pkg/longmod.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add longmod"], cwd=str(repo), check=True)

    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=12, enable_v4=True)
    agent.witness.record_read("pkg/longmod.py", 1, 35)
    r1 = agent.debugger.apply_guarded_edit("pkg/longmod.py", "X_2 = 2", "X_2 = 20")
    assert r1.applied
    # Disjoint edit 25 lines away -> ALLOWED cleanly (e.g. helper + caller!)
    r2 = agent.debugger.apply_guarded_edit("pkg/longmod.py", "X_28 = 28", "X_28 = 280")
    assert r2.applied
    # Third edit without verification -> BLOCKED by JS-05!
    r3 = agent.debugger.apply_guarded_edit("pkg/longmod.py", "X_15 = 15", "X_15 = 150")
    assert not r3.applied and r3.status == "JS05_ANTI_CASCADE_BLOCK"


def test_end_to_end_v4_deepswe_feature_create_file(tmp_path: Path):
    """Simulates a DeepSWE multi-file feature task using `create_file` + `git diff` inclusion + `revert_file`."""
    repo = _init_mini_git_repo(tmp_path)
    feature_issue = (
        "# Persistent Analysis Cache Feature\n\n"
        "## Overview\nImplement a new persistent cache module `pkg/cache.py` and add support for "
        "caching results in `pkg/caller.py`.\n\n"
        "## Requirements\n- Create a new class `ResultCache` in `pkg/cache.py`.\n"
        "- Preserve backwards compatibility for `pkg/caller.py`.\n"
    )
    assert detect_task_mode(feature_issue) == "feature"

    scripted_turns = [
        # Turn 1: Create new base module `pkg/cache.py` (RZ-04 Muqaddimāt first!)
        '```tool\n{"tool": "create_file", "args": {"path": "pkg/cache.py", "content": "class ResultCache:\\n    def __init__(self):\\n        self._store = {}\\n    def get(self, key):\\n        return self._store.get(key)\\n    def set(self, key, val):\\n        self._store[key] = val\\n"}}\n```',
        # Turn 2: Read caller & wire cache
        '```tool\n{"tool": "read_file", "args": {"path": "pkg/caller.py", "start_line": 1, "end_line": 30}}\n```',
        # Turn 3: Edit caller cleanly
        '```tool\n{"tool": "apply_edit", "args": {"path": "pkg/caller.py", "old_text": "def ratio(x: float, y: float) -> float:\\n    return Engine().divide(x, y)", "new_text": "from pkg.cache import ResultCache\\n\\n_CACHE = ResultCache()\\n\\ndef ratio(x: float, y: float) -> float:\\n    val = _CACHE.get((x, y))\\n    if val is None:\\n        val = Engine().divide(x, y)\\n        _CACHE.set((x, y), val)\\n    return val"}}\n```',
        # Turn 4: Verify with non-vacuous reproducer
        '```tool\n{"tool": "run_reproducer", "args": {"code": "from pkg.cache import ResultCache\\nfrom pkg.caller import ratio\\nc = ResultCache(); c.set(\'k\', 7); assert c.get(\'k\') == 7\\nassert ratio(10, 2) == 5.0\\n"}}\n```',
        # Turn 5: Verify repo tests pass
        '```tool\n{"tool": "run_tests", "args": {"command": "python3 -m pytest -q tests/test_calc.py"}}\n```',
        # Turn 6: Finish cleanly
        '```tool\n{"tool": "finish", "args": {"summary": "Implemented ResultCache and wired ratio() caching."}}\n```',
    ]
    idx = {"i": 0}

    def fake_chat(_msgs: List[Dict[str, str]]) -> str:
        i = idx["i"]
        idx["i"] += 1
        return scripted_turns[i]

    agent = KhalilSWEAgent(repo, fake_chat, mode="khalil_swe", max_turns=16, enable_v4=True)
    res = agent.run(feature_issue)

    assert res.task_mode == "feature"
    assert res.finished_cleanly
    assert res.repo_tests_passed
    # Crucial DeepSWE check: newly created `pkg/cache.py` MUST appear inside unified `git diff`!
    assert "+++ b/pkg/cache.py" in res.diff
    assert "+++ b/pkg/caller.py" in res.diff
    assert "class ResultCache" in res.diff
    # Also verify `revert_file` cleanly removes a newly created file!
    msg = agent.debugger.revert_file("pkg/cache.py")
    assert "Removed newly created file" in msg
    assert not (repo / "pkg" / "cache.py").exists()


def test_v42_mb01_lru_safe_rz01_never_deadlocks():
    """MB-01 + RZ-01 (v4.2): LRU-evicted reads are always allowed; pinned duplicate warns ONCE, never deadlocks."""
    gov = QarafiGovernor(max_turns=16, task_mode="bugfix")
    args = {"path": "pkg/calc.py", "symbol": "Engine.divide"}

    # 1st read -> allowed
    d1 = gov.evaluate_tool_gate("read_symbol", args, current_turn=1, has_patch=False, is_currently_pinned=False)
    assert d1.allowed

    # 2nd read when LRU-evicted (`is_currently_pinned=False`) -> ALLOWED cleanly by MB-01 Amān al-Labs!
    d2 = gov.evaluate_tool_gate("read_symbol", args, current_turn=2, has_patch=False, is_currently_pinned=False)
    assert d2.allowed

    # 3rd read when STILL pinned -> warns ONCE (RZ-01)
    d3 = gov.evaluate_tool_gate("read_symbol", args, current_turn=3, has_patch=False, is_currently_pinned=True)
    assert not d3.allowed and d3.gate_code == "RZ01_CYCLE_BLOCK"

    # 4th read if model still insists -> served cleanly (ZERO multi-turn refusal deadlock!)
    d4 = gov.evaluate_tool_gate("read_symbol", args, current_turn=4, has_patch=False, is_currently_pinned=True)
    assert d4.allowed


def test_v42_gh01_tard_aks_boundary_audit(tmp_path: Path):
    """GH-01 Tard+Aks (v4.2): 1-assertion narrow post-edit repro triggers boundary audit; >=2 assertions pass cleanly."""
    repo = _init_mini_git_repo(tmp_path)
    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=12, enable_v4=True)
    _spec, stack = agent.build_khalil_root_frame("Bug in `Engine.divide` in `pkg/calc.py`: zero denominator.")
    counters = {"tawaqquf_blocks": 0, "js05_blocks": 0, "jk03_rollbacks": 0, "repo_tests_ran": False, "repo_tests_passed": False}

    # Failing pre-edit repro
    agent.execute_turn_tools(
        [("run_reproducer", {"code": "from pkg.calc import Engine\ntry:\n    Engine().divide(1, 0)\n    assert False\nexcept ValueError:\n    pass\n"})],
        stack,
        counters,
    )
    assert agent.debugger.repro_confirmed_failing

    # Witness + edit
    agent.execute_turn_tools([("read_symbol", {"path": "pkg/calc.py", "symbol": "Engine.divide"})], stack, counters)
    agent.execute_turn_tools(
        [("apply_edit", {"path": "pkg/calc.py", "old_text": "        return a / b", "new_text": "        if b == 0:\n            raise ValueError('zero')\n        return a / b"})],
        stack,
        counters,
    )
    # Narrow 1-assertion post-edit reproducer (Tard only!)
    agent.execute_turn_tools(
        [("run_reproducer", {"code": "from pkg.calc import Engine\nassert Engine().divide(6, 2) == 3.0\n"})],
        stack,
        counters,
    )
    assert counters.get("max_post_edit_repro_assertions") == 1
    stack.current_turn = 5
    fin1, names1, out1 = agent.execute_turn_tools([("finish", {"summary": "done"})], stack, counters)
    assert fin1 is False and names1 == ["finish_audit"]
    assert "GH-01 TARD+AKS" in out1


def test_v42_live_rz02_differential_probe_execution(tmp_path: Path):
    """RZ-02 live execution oracle: executes discriminating probe in isolated worktrees to pick the true patch."""
    import shutil

    repo = _init_mini_git_repo(tmp_path)
    # Patch A: fixes b==0 only for positive a (BUGGY when a==0 or negative!)
    patch_a = CandidatePatch(
        candidate_id="cand_buggy",
        diff=(
            "diff --git a/pkg/calc.py b/pkg/calc.py\n"
            "--- a/pkg/calc.py\n"
            "+++ b/pkg/calc.py\n"
            "@@ -1,3 +1,5 @@\n"
            " class Engine:\n"
            "     def divide(self, a: float, b: float) -> float:\n"
            "+        if a > 0 and b == 0:\n"
            "+            raise ValueError('zero')\n"
            "         return a / b\n"
        ),
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
    )
    # Patch B: fixes b==0 for ALL numerators (CORRECT!)
    patch_b = CandidatePatch(
        candidate_id="cand_correct",
        diff=(
            "diff --git a/pkg/calc.py b/pkg/calc.py\n"
            "--- a/pkg/calc.py\n"
            "+++ b/pkg/calc.py\n"
            "@@ -1,3 +1,5 @@\n"
            " class Engine:\n"
            "     def divide(self, a: float, b: float) -> float:\n"
            "+        if b == 0:\n"
            "+            raise ValueError('zero')\n"
            "         return a / b\n"
        ),
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
    )

    def _copy_wt(_rp, _bc, dst, _cd):
        shutil.copytree(repo, dst)
        return dst

    # 1. Vacuous probe rejected by IR-04 -> returns None (no bogus decision!)
    vac_win = execute_rz02_differential_probe_on_repo(
        "mini/repo", "HEAD", patch_a, patch_b, "```python\nprint('hi')\n```",
        cache_dir=tmp_path, worktree_fn=_copy_wt,
    )
    assert vac_win is None

    # 2. Discriminating edge probe testing negative numerator `divide(-5, 0)` cleanly splits A vs B!
    disc_probe = (
        "```python\n"
        "from pkg.calc import Engine\n"
        "e = Engine()\n"
        "assert e.divide(6, 2) == 3.0\n"
        "try:\n"
        "    e.divide(-5, 0)\n"
        "    assert False, 'expected ValueError for negative numerator'\n"
        "except ValueError:\n"
        "    pass\n"
        "```"
    )
    win_id = execute_rz02_differential_probe_on_repo(
        "mini/repo", "HEAD", patch_a, patch_b, disc_probe,
        cache_dir=tmp_path, worktree_fn=_copy_wt,
    )
    assert win_id == "cand_correct"


def test_v43_feature_mode_qr02_phase1_and_phase2_wiring_throttle(tmp_path: Path):
    """
    Tests KhalilSWE v4.3 DeepSWE feature-mode QR-02 upgrades:
      1. Phase-1 recon cap: allows reads on Turns 1-7, hard-throttles read_file at Turn 8 if zero edits.
      2. Phase-2 wiring cap: after `create_file`, allows 4 consecutive read turns to inspect callers/CLI,
         then hard-throttles Turn 5 read until `apply_edit` or `run_reproducer`/`run_tests` resets streak!
      3. `bugfix` mode stays 100% unaffected (no Turn-8 block when >5 turns remain).
      4. `create_file` pins up to 4500 chars and emits `[RZ-04 NEXT STEP]`.
    """
    gov_feat = QarafiGovernor(max_turns=28, task_mode="feature")
    # Turn 7 with 0 edits -> allowed
    d7 = gov_feat.evaluate_tool_gate("read_file", {"path": "a.py", "start_line": 1}, current_turn=7, has_patch=False)
    assert d7.allowed
    # Turn 8 with 0 edits -> BLOCKED by QR-02 Phase 1!
    d8 = gov_feat.evaluate_tool_gate("read_file", {"path": "b.py", "start_line": 1}, current_turn=8, has_patch=False)
    assert not d8.allowed and d8.gate_code == "QR02_MEANS_THROTTLE" and "Phase 1" in d8.reason

    # Bugfix mode at Turn 8/16 (9 turns left) is NOT blocked by Phase 1!
    gov_bug = QarafiGovernor(max_turns=16, task_mode="bugfix")
    db8 = gov_bug.evaluate_tool_gate("read_file", {"path": "b.py", "start_line": 1}, current_turn=8, has_patch=False)
    assert db8.allowed

    # Phase 2 wiring cap: after creating `cache.py`, 4 consecutive read turns allowed, 5th blocked!
    gov_feat.record_turn_outcome(did_action=True)
    for k in range(1, 5):
        dk = gov_feat.evaluate_tool_gate(
            "read_file", {"path": f"f{k}.py", "start_line": 1}, current_turn=8 + k, has_patch=True, modified_files=["pkg/cache.py"]
        )
        assert dk.allowed
        gov_feat.record_turn_outcome(did_action=False)
    d_block = gov_feat.evaluate_tool_gate(
        "read_file", {"path": "f5.py", "start_line": 1}, current_turn=13, has_patch=True, modified_files=["pkg/cache.py"]
    )
    assert not d_block.allowed and d_block.gate_code == "QR02_MEANS_THROTTLE" and "Phase 2 Wiring" in d_block.reason
    # Action (`apply_edit`) resets the read streak cleanly!
    d_act = gov_feat.evaluate_tool_gate("apply_edit", {"path": "pkg/core.py"}, current_turn=13, has_patch=True)
    assert d_act.allowed
    gov_feat.record_turn_outcome(did_action=True)
    d_after = gov_feat.evaluate_tool_gate("read_file", {"path": "f6.py", "start_line": 1}, current_turn=14, has_patch=True)
    assert d_after.allowed

    # Verify create_file pins >2600 chars & appends RZ-04 next-step wiring hint
    repo = _init_mini_git_repo(tmp_path)
    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=28, task_mode="feature", enable_v4=True)
    _spec, stack = agent.build_khalil_root_frame("# Add persistent cache\nImplement a new persistent cache module.")
    big_mod = "\n".join([f"VAL_{i} = {i}  # padding line for full pinning verification" for i in range(70)]) + "\n"
    assert len(big_mod) > 3200
    msg = agent._tool_create_file({"path": "pkg/big_cache.py", "content": big_mod}, stack=stack)
    assert "[CREATED]" in msg and "[RZ-04 NEXT STEP]" in msg
    pinned = stack.witnessed_snippets["pkg/big_cache.py:1-70"]
    assert "VAL_65" in pinned and len(pinned) > 3200


def test_v431_missing_brace_json_repair_and_nondeadlocking_qr02():
    """
    Tests KhalilSWE v4.3.1 exact fixes for the 2 DeepSWE v4.3 failure modes:
      1. Missing-outer-brace JSON repair recovers `{"tool": "create_file", "args": {...}\n``` ` and `[...]`.
      2. AZ-01 x QR-02 Catch-22 eliminated: un-witnessed integration files are NEVER blocked after a patch,
         and QR-02 fires at most ONCE per phase/streak (never 10+ consecutive turns!).
    """
    from khalil_swe.khalil_swe_agent import parse_tool_calls

    # Exact `bandit` T9-T11 typo: closed `"args"` with `}` but omitted outer `}`
    raw_obj = '```tool\n{"tool": "create_file", "args": {"path": "bandit/core/cache.py", "content": "X = 1\\n"}\n```'
    c1 = parse_tool_calls(raw_obj)
    assert len(c1) == 1 and c1[0][0] == "create_file" and c1[0][1]["path"] == "bandit/core/cache.py"

    # Exact `cattrs` T9-T10 array typo: closed `"args"` with `}` then `]` without outer `}`
    raw_arr = '```tool\n[{"tool": "apply_edit", "args": {"path": "a.py", "old_text": "a", "new_text": "b"}]\n```'
    c2 = parse_tool_calls(raw_arr)
    assert len(c2) == 1 and c2[0][0] == "apply_edit" and c2[0][1]["new_text"] == "b"

    # Non-deadlocking QR-02 Phase 1: blocks ONCE at Turn 8, then allows Turn 9 read (never deadlocks 15 turns!)
    gov = QarafiGovernor(max_turns=28, task_mode="feature")
    d8 = gov.evaluate_tool_gate("read_file", {"path": "a.py"}, current_turn=8, has_patch=False)
    assert not d8.allowed and d8.gate_code == "QR02_MEANS_THROTTLE"
    d9 = gov.evaluate_tool_gate("read_file", {"path": "b.py"}, current_turn=9, has_patch=False)
    assert d9.allowed

    # AZ-01 x QR-02 Phase 2: after creating `cache.py` and 4 reads, reading an UN-WITNESSED file (`core.py`)
    # is ALLOWED (never Catch-22!), while reading an already-witnessed file blocks at most ONCE!
    gov.record_turn_outcome(did_action=True)
    for _ in range(4):
        gov.record_turn_outcome(did_action=False)
    d_unwit = gov.evaluate_tool_gate(
        "read_file", {"path": "vulture/core.py"}, current_turn=14, has_patch=True, is_file_witnessed=False
    )
    assert d_unwit.allowed
    d_wit1 = gov.evaluate_tool_gate(
        "read_file", {"path": "vulture/cache.py"}, current_turn=15, has_patch=True, is_file_witnessed=True
    )
    assert not d_wit1.allowed and d_wit1.gate_code == "QR02_MEANS_THROTTLE"
    d_wit2 = gov.evaluate_tool_gate(
        "read_file", {"path": "vulture/cache.py", "start_line": 20}, current_turn=16, has_patch=True, is_file_witnessed=True
    )
    assert d_wit2.allowed


def test_v440_bugfix_qr02_arg_normalizer_and_ir04_unittest_asserts():
    """
    Tests KhalilSWE v4.4.0 forensic SWE-100 fixes:
      1. Bugfix QR-02 NEVER blocks reading an un-witnessed file (AZ-01 Shart protected) and warns at most ONCE.
      2. Tool-call parser normalizes flat args, `arguments` dicts/JSON-strings, and `name`/`parameters` schemas
         (curing the silent `{}` args bug seen on django-16631 & django-15973!).
      3. IR-04 recognizes all Python/Django `assert*` helpers (assertRaisesMessage, assertIsNone, etc.).
    """
    from khalil_swe.khalil_swe_agent import parse_tool_calls

    # 1. Bugfix QR-02: un-witnessed read_file / read_symbol at rem<=5 is ALLOWED; search_repo blocks ONCE only
    gov = QarafiGovernor(max_turns=16, task_mode="bugfix")
    d_unwit = gov.evaluate_tool_gate(
        "read_file", {"path": "django/db/models/query.py", "start_line": 1}, current_turn=12, has_patch=False, is_file_witnessed=False
    )
    assert d_unwit.allowed
    d_unwit_sym = gov.evaluate_tool_gate(
        "read_symbol", {"path": "django/db/models/sql/compiler.py", "symbol": "SQLCompiler.as_sql"}, current_turn=13, has_patch=False, is_file_witnessed=False
    )
    assert d_unwit_sym.allowed
    # First search_repo at rem<=5 gets ONE nudge
    d_srch1 = gov.evaluate_tool_gate("search_repo", {"pattern": "as_sql"}, current_turn=14, has_patch=False)
    assert not d_srch1.allowed and d_srch1.gate_code == "QR02_MEANS_THROTTLE"
    # Second read/search is ALLOWED (never burns Turns 12..16 deadlocked!)
    d_srch2 = gov.evaluate_tool_gate("search_repo", {"pattern": "get_group_by"}, current_turn=15, has_patch=False)
    assert d_srch2.allowed

    # 2. Tool-call schema normalization (flat args, arguments dict, stringified arguments, name+parameters)
    flat_call = parse_tool_calls('```tool\n{"tool": "read_file", "path": "pkg/a.py", "start_line": 10, "end_line": 50}\n```')
    assert flat_call == [("read_file", {"path": "pkg/a.py", "start_line": 10, "end_line": 50})]
    oai_call = parse_tool_calls('```tool\n{"name": "search_repo", "arguments": "{\\"pattern\\": \\"Model\\"}"}\n```')
    assert oai_call == [("search_repo", {"pattern": "Model"})]
    param_call = parse_tool_calls('```tool\n[{"tool": "read_symbol", "parameters": {"path": "pkg/a.py", "symbol": "Foo.bar"}}]\n```')
    assert param_call == [("read_symbol", {"path": "pkg/a.py", "symbol": "Foo.bar"})]

    # 3. IR-04 unittest/Django assert* whitelist
    dj_repro = (
        "import unittest\n"
        "class T(unittest.TestCase):\n"
        "    def test_it(self):\n"
        "        self.assertIsNone(None)\n"
        "        with self.assertRaisesMessage(ValueError, 'bad'):\n"
        "            raise ValueError('bad')\n"
    )
    rep = audit_reproducer_ir04(dj_repro)
    assert not rep.is_vacuous and rep.assertion_count >= 2
    # Still blocks vacuous print-only script!
    assert audit_reproducer_ir04("print('looks ok')").is_vacuous


def test_v450_qwen4_token_id_encoding_effort_mapping_and_fp8_detect(tmp_path: Path):
    """
    Tests KhalilSWE v4.5.0 native Qwen4-35B-A3B support on CPU:
      1. Auto-detects Qwen4 tokenizer (`chat_template=None` / `name_or_path` containing `qwen4`).
      2. Maps `reasoning_effort="medium"` -> `"high"` on Qwen4 (never triggers Qwen4 ValueError!) while keeping `"medium"` on Qwen3.8.
      3. Uses `tokenize=True` + `{"prompt_token_ids": [...]}` for vLLM without calling Jinja `tokenize=False`.
      4. Decodes `</think>` control token ID (`248069`) accurately even when `skip_special_tokens=True` stripped it from `.text`.
      5. Detects pre-quantized FP8 checkpoints (`quantization_config`) and defaults `max_model_len=32768` for `qwen4_moe`.
    """
    import json
    from types import SimpleNamespace
    from khalil_swe.eval_swebench_vllm_gpu import (
        _decode_qwen4_output,
        _detect_model_loading_profile,
        _format_chat_ids,
        _get_think_close_token_id,
        _is_qwen4_tokenizer,
        _make_vllm_prompt,
        _normalize_reasoning_effort_for_tok,
    )
    from khalil_swe.khalil_swe_agent import OpenAICompatClient, _normalize_reasoning_effort

    class _MockQwen4Tokenizer:
        name_or_path = "Qwen/Qwen4-35B-A3B-FP8"
        chat_template = None
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return {"<think>": 248068, "</think>": 248069}.get(tok_str, 0)

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                                enable_thinking=True, reasoning_effort="high", preserve_thinking=False):
            if not tokenize:
                raise RuntimeError("Qwen4 requires tokenize=True")
            if reasoning_effort not in ("xhigh", "high", "low", "off"):
                raise ValueError(f"unsupported reasoning_effort: {reasoning_effort}")
            return {"input_ids": [248045, 10, 20, 248068]}

        def decode(self, ids, skip_special_tokens=True) -> str:
            vocab = {101: "Plan fix.", 202: '```tool\n{"tool": "finish", "args": {"summary": "ok"}}\n```', 248069: "</think>"}
            return "".join(vocab.get(i, "") for i in ids if not (skip_special_tokens and i == 248069))

    class _MockQwen38Tokenizer:
        name_or_path = "enver/rootformer-omni-v25-arabic-code-27b"
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False, reasoning_effort="medium"):
            assert tokenize is False and reasoning_effort == "medium"
            return "PROMPT_Q38"

        def encode(self, txt: str):
            return [1, 2, 3]

    q4_tok = _MockQwen4Tokenizer()
    q38_tok = _MockQwen38Tokenizer()
    assert _is_qwen4_tokenizer(q4_tok) and not _is_qwen4_tokenizer(q38_tok)
    assert _normalize_reasoning_effort_for_tok(q4_tok, "medium") == "high"
    assert _normalize_reasoning_effort_for_tok(q38_tok, "medium") == "medium"
    assert _get_think_close_token_id(q4_tok) == 248069

    ids = _format_chat_ids(q4_tok, [{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort="medium")
    assert ids == [248045, 10, 20, 248068]
    p_q4 = _make_vllm_prompt(q4_tok, [{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort="medium")
    assert p_q4 == {"prompt_token_ids": [248045, 10, 20, 248068]}
    assert _make_vllm_prompt(q38_tok, [{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort="medium") == "PROMPT_Q38"

    # Special-token-stripped vLLM text still detects `</think>` via token_ids=[101, 248069, 202]!
    fake_out = SimpleNamespace(token_ids=[101, 248069, 202], text='Plan fix.```tool\n{"tool": "finish", "args": {"summary": "ok"}}\n```')
    full_reply, closed, th_ids, th_tail = _decode_qwen4_output(q4_tok, fake_out, 248069)
    assert closed is True and th_ids == [101] and "Plan fix." in th_tail and "</think>" in full_reply

    # OpenAICompatClient reasoning_effort normalization
    assert _normalize_reasoning_effort("Qwen/Qwen4-35B-A3B-FP8", "medium") == "high"
    assert _normalize_reasoning_effort("enver/rootformer-omni-v25-arabic-code-27b", "auto") == "medium"
    c4 = OpenAICompatClient("http://127.0.0.1:8000", "Qwen/Qwen4-35B-A3B-FP8")
    assert c4.reasoning_effort == "high"

    # Pre-quantized FP8 + 32K detection from local config.json
    fp8_dir = tmp_path / "qwen4_fp8_local"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"], "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )
    prof = _detect_model_loading_profile(str(fp8_dir))
    assert prof["is_prequantized"] is True and prof["is_qwen4"] is True and prof["default_max_model_len"] == 32768

    bf16_dir = tmp_path / "omni_v25_3_local"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    prof2 = _detect_model_loading_profile(str(bf16_dir))
    assert prof2["is_prequantized"] is False and prof2["is_qwen4"] is False and prof2["default_max_model_len"] == 16384


def test_v451_qwen4_native_xml_tool_calls_and_lenient_json():
    """
    Tests KhalilSWE v4.5.1 parser fixes curing the 92 Qwen4 `closed=True` PARSE_ERRORs:
      1. Native Qwen4 XML `<function=...><parameter=...>...</parameter></function>` preserving exact indentation.
      2. Multiple batched XML calls + integer coercion (`start_line`, `end_line`).
      3. Trailing commas, bare ``` fences, and literal newlines inside JSON strings (`strict=False`).
    """
    from khalil_swe.khalil_swe_agent import parse_tool_calls

    xml_reply = (
        "<think>Need to inspect and edit.</think>\n"
        "<tool_call>\n"
        "<function=apply_edit>\n"
        "<parameter=path>\n"
        "django/db/models/query.py\n"
        "</parameter>\n"
        "<parameter=old_text>\n"
        "    def count(self):\n"
        "        return 1\n"
        "</parameter>\n"
        "<parameter=new_text>\n"
        "    def count(self):\n"
        "        return 2\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    c1 = parse_tool_calls(xml_reply)
    assert len(c1) == 1 and c1[0][0] == "apply_edit"
    assert c1[0][1]["path"] == "django/db/models/query.py"
    assert c1[0][1]["old_text"] == "    def count(self):\n        return 1"
    assert c1[0][1]["new_text"] == "    def count(self):\n        return 2"

    batch_xml = (
        "<function=read_file>\n<parameter=path>\npkg/a.py\n</parameter>\n"
        "<parameter=start_line>\n10\n</parameter>\n<parameter=end_line>\n50\n</parameter>\n</function>\n"
        "<function=search_repo>\n<parameter=pattern>\ndef foo\n</parameter>\n</function>"
    )
    c2 = parse_tool_calls(batch_xml)
    assert c2 == [
        ("read_file", {"path": "pkg/a.py", "start_line": 10, "end_line": 50}),
        ("search_repo", {"pattern": "def foo"}),
    ]

    # Bare fence + trailing comma + literal newline inside string
    messy_json = '```\n{"tool": "run_reproducer", "args": {"code": "x = 1\nassert x == 1",},}\n```'
    c3 = parse_tool_calls(messy_json)
    assert len(c3) == 1 and c3[0][0] == "run_reproducer" and "assert x == 1" in c3[0][1]["code"]


def test_v452_stale_flag_reset_failing_repo_finish_guard_and_gh06_finished_cleanly(tmp_path: Path):
    """
    Tests KhalilSWE v4.5.2 CPU upgrades grounded in our 34 SWE-100 & 72 Harvest failure audits:
      1. `apply_guarded_edit` resets stale `repro_now_passing` (curing `sympy-15599` false Tier-3 after broken edit).
      2. Post-patch `run_reproducer` passing (`rc==0`) sets `repro_now_passing=True` even when pre-edit Lawlā was skipped
         (curing `django-13406`/`15525`), and >=2 consecutive post-patch repro failures emit the QR-02/RZ-01 loop breaker.
      3. `CandidatePatch.execution_tier` demotes `repo_tests_ran=True, repo_tests_passed=False` to Tier 1, and
         `arbitrate_candidates_gh06` prefers `finished_cleanly=True` over truncated Turn-20 ties (`django-14500`).
      4. `execute_turn_tools` blocks premature `finish` when `repo_tests_passed=False` (`sympy-23262`/`21596`).
    """
    from khalil_swe import __version__
    from khalil_swe.polarity_arbiter import CandidatePatch, arbitrate_candidates_gh06

    assert __version__ == "4.5.2"

    # (A) GH-06 execution_tier & finished_cleanly preference
    c_broken_repo_test = CandidatePatch(
        "c_fail_repo",
        "diff --git a/x.py b/x.py\n+x = 1\n",
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
        repo_tests_passed=False,
        repo_tests_ran=True,
        finished_cleanly=True,
    )
    assert c_broken_repo_test.execution_tier == 1

    c_clean_t2 = CandidatePatch(
        "c_clean",
        "diff --git a/x.py b/x.py\n+x = 2\n",
        repro_confirmed_failing_before=False,
        repro_passed_after=False,
        repo_tests_passed=True,
        repo_tests_ran=True,
        finished_cleanly=True,
    )
    c_unfin_t2 = CandidatePatch(
        "c_unfin",
        "diff --git a/x.py b/x.py\n+x = 3\n",
        repro_confirmed_failing_before=False,
        repro_passed_after=False,
        repo_tests_passed=True,
        repo_tests_ran=True,
        finished_cleanly=False,
    )
    win = arbitrate_candidates_gh06([c_unfin_t2, c_clean_t2])
    assert win is not None and win.candidate_id == "c_clean"

    # (B) Live agent: stale `repro_now_passing` reset, post-patch repro loop breaker, and failing-repo-tests finish audit
    repo = _init_mini_git_repo(tmp_path)
    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=16, enable_v4=True)
    _, stack = agent.build_khalil_root_frame("Fix Engine.divide zero division bug in pkg/calc.py")
    counters = {
        "tawaqquf_blocks": 0,
        "js05_blocks": 0,
        "jk03_rollbacks": 0,
        "repo_tests_ran": False,
        "repo_tests_passed": False,
    }
    stack.current_turn = 1
    agent.execute_turn_tools([("read_file", {"path": "pkg/calc.py", "start_line": 1, "end_line": 30})], stack, counters)

    # Apply first edit (without pre-edit Lawlā) -> post-patch repro passes -> repro_now_passing becomes True!
    stack.current_turn = 2
    agent.execute_turn_tools(
        [("apply_edit", {"path": "pkg/calc.py", "old_text": "return a / b", "new_text": "return 0.0 if b == 0 else a / b"})],
        stack,
        counters,
    )
    assert not agent.debugger.repro_now_passing
    stack.current_turn = 3
    agent.execute_turn_tools(
        [("run_reproducer", {"code": "from pkg.calc import Engine\nassert Engine().divide(4, 2) == 2.0\nassert Engine().divide(1, 0) == 0.0\n"})],
        stack,
        counters,
    )
    assert agent.debugger.repro_now_passing is True

    # Apply a NEW edit -> stale `repro_now_passing` MUST reset to False immediately!
    stack.current_turn = 4
    agent.execute_turn_tools(
        [("apply_edit", {"path": "pkg/calc.py", "old_text": "return 0.0 if b == 0 else a / b", "new_text": "return -1.0 if b == 0 else a / b"})],
        stack,
        counters,
    )
    assert agent.debugger.repro_now_passing is False

    # Two consecutive failing post-patch reproducers -> emits QR-02 / RZ-01 REPRO LOOP GUARD!
    stack.current_turn = 5
    _, _, obs_r1 = agent.execute_turn_tools([("run_reproducer", {"code": "assert 1 == 2"})], stack, counters)
    assert "REPRO LOOP GUARD" not in obs_r1
    stack.current_turn = 6
    _, _, obs_r2 = agent.execute_turn_tools([("run_reproducer", {"code": "assert 1 == 3"})], stack, counters)
    assert "REPRO LOOP GUARD" in obs_r2

    # Failing `run_tests` followed by `finish` -> caught by `[JK-03 / SH-03 FAILING REPO TESTS AUDIT]`!
    stack.current_turn = 7
    agent.execute_turn_tools([("run_tests", {"command": "python3 -c 'import sys; sys.exit(1)'"})], stack, counters)
    assert counters["repo_tests_ran"] is True and counters["repo_tests_passed"] is False
    stack.current_turn = 8
    fin, names, obs_fin = agent.execute_turn_tools([("finish", {"summary": "done"})], stack, counters)
    assert fin is False and "finish_audit" in names and "FAILING REPO TESTS AUDIT" in obs_fin
