#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive pytest unit tests for all 7 Untapped KhalilAlgoWorks algorithms inside KhalilSWE."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from khalil_swe.azhari_witness import AzhariWitnessLedger
from khalil_swe.jawhari_ast_index import JawhariASTIndex, canonical_root_key
from khalil_swe.khalil_swe_agent import KhalilSWEAgent, parse_tool_call
from khalil_swe.mubarrad_context import ProtectedFrameStack, compress_log_aman_al_labs
from khalil_swe.polarity_arbiter import (
    CandidatePatch,
    arbitrate_candidates_gh06,
    build_zh02_polarity_audit_prompt,
    parse_zh02_verdicts,
)
from khalil_swe.spec_compiler import compile_issue_spec
from khalil_swe.zajjaji_debugger import ZajjajiCounterfactualDebugger


def _make_mini_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "calc").mkdir()
    (repo / "calc" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "calc" / "rates.py").write_text(
        '''def compute_discount(price: float, pct: float) -> float:
    """Apply percentage discount to price."""
    if pct < 0 or pct > 100:
        raise ValueError("invalid discount")
    # Bug: adds instead of subtracts!
    return price * (1.0 + pct / 100.0)


def format_currency(amount: float) -> str:
    return f"${amount:.2f}"
''',
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_rates.py").write_text(
        '''from calc.rates import format_currency, compute_discount
import pytest


def test_format_currency():
    assert format_currency(12.5) == "$12.50"


def test_invalid_discount_raises():
    with pytest.raises(ValueError):
        compute_discount(100.0, -5.0)
''',
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
        cwd=str(repo),
        check=True,
    )
    return repo


def test_ak02_demorgan_and_fs01_fs03():
    issue = """
    In `calc/rates.py`, `compute_discount` must not return a larger value or raise TypeError on floats.
    Traceback (most recent call last):
      File "/env/site-packages/calc/rates.py", line 6, in compute_discount
    ValueError: unexpected result
    """
    spec = compile_issue_spec(issue)
    assert spec.speech_act == "BUG_FIX"
    assert spec.complexity_tier == "MULTI_FILE_HIGH_RISK"
    assert "calc/rates.py" in spec.mentioned_files
    assert ("calc/rates.py", 6) in spec.traceback_anchors
    assert "ValueError" in spec.mentioned_exceptions
    assert len(spec.demorgan_warnings) >= 1
    assert "NOT(" in spec.demorgan_warnings[0].formal_logic and "AND NOT(" in spec.demorgan_warnings[0].formal_logic


def test_jw02_reverse_suffix_and_jw03_root_key(tmp_path: Path):
    repo = _make_mini_git_repo(tmp_path)
    assert canonical_root_key("ComputeDiscount") == canonical_root_key("compute_discount")
    idx = JawhariASTIndex(repo)
    spec = compile_issue_spec("`compute_discount` in `calc/rates.py` raises ValueError unexpectedly.")
    leads = idx.localize_for_spec(spec)
    assert leads and leads[0][0] == "calc/rates.py"
    # JW-02 Reverse-Suffix lookup by return type `str` and exception `ValueError`
    str_funcs = idx.lookup_by_output_contract(return_type="str")
    assert any(r.name == "format_currency" for r in str_funcs)
    val_err_funcs = idx.lookup_by_output_contract(exception_name="ValueError")
    assert any(r.name == "compute_discount" for r in val_err_funcs)


def test_az01_tawaqquf_js05_anticascade_and_jk03_rollback(tmp_path: Path):
    repo = _make_mini_git_repo(tmp_path)
    witness = AzhariWitnessLedger(repo)
    dbg = ZajjajiCounterfactualDebugger(repo, witness)

    # 1. AZ-01 Tawaqquf blocks editing unread file
    r1 = dbg.apply_guarded_edit("calc/rates.py", "1.0 + pct", "1.0 - pct")
    assert not r1.applied and r1.status == "TAWAQQUF_QUARANTINE"

    # Record reading lines 1-11
    witness.record_read("calc/rates.py", 1, 11)

    # 2. AZ-03 Mushafahah blocks syntax error BEFORE disk write
    r_syn = dbg.apply_guarded_edit("calc/rates.py", "return price * (1.0 + pct / 100.0)", "return price * (1.0 -")
    assert not r_syn.applied and r_syn.status == "SYNTAX_ERROR"

    # 3. Lock passing baseline test via JK-03
    rc, _ = dbg.run_test_command("python3 -m pytest -q tests/test_rates.py")
    assert rc == 0

    # 4. Regression edit triggers automatic JK-03 rollback!
    r_reg = dbg.apply_guarded_edit(
        "calc/rates.py",
        'return f"${amount:.2f}"',
        'return f"EUR {amount:.2f}"',
    )
    assert not r_reg.applied and r_reg.rolled_back and r_reg.status == "JK03_MONOTONIC_ROLLBACK"
    assert '"${amount:.2f}"' in (repo / "calc" / "rates.py").read_text(encoding="utf-8")

    # 5. Valid edit succeeds, then JS-05 blocks immediate second unverified edit on same file!
    dbg.locked_passing_commands.clear()  # test JS-05 when no locked tests auto-run
    r_ok = dbg.apply_guarded_edit("calc/rates.py", "1.0 + pct", "1.0 - pct", auto_check_locked_tests=False)
    assert r_ok.applied
    r_cascade = dbg.apply_guarded_edit("calc/rates.py", "1.0 - pct", "1.0 - 0.5 * pct", auto_check_locked_tests=False)
    assert not r_cascade.applied and r_cascade.status == "JS05_ANTI_CASCADE_BLOCK"


def test_mb01_aman_al_labs_and_ak05_protected_frame():
    noisy = "\n".join(
        ["collecting ..."]
        + [f"DEBUG noise line {i}" for i in range(180)]
        + ['  File "calc/rates.py", line 6, in compute_discount', "    return price * (1.0 + pct / 100.0)", "AssertionError: 110.0 != 90.0", "1 failed, 2 passed in 0.12s"]
    )
    comp = compress_log_aman_al_labs(noisy, max_chars=900)
    assert len(comp) <= 900
    assert 'File "calc/rates.py", line 6' in comp
    assert "AssertionError: 110.0 != 90.0" in comp

    stack = ProtectedFrameStack("SYS", "ISSUE", "BRIEF", "LEADS", max_verbatim_recent_turns=2)
    for i in range(5):
        stack.push_turn(f"Turn {i} assistant", f"Turn {i} result")
    msgs = stack.render_messages()
    assert "PROTECTED ROOT FRAME [AK-05]" in msgs[1]["content"]
    assert "COMPRESSED PRIOR TURNS [MB-01" in msgs[2]["content"]


def test_zh02_polarity_and_gh06_arbitration():
    spec = compile_issue_spec("compute_discount must not add the discount or mutate inputs. It should subtract pct.")
    prompt = build_zh02_polarity_audit_prompt("issue", spec, "- 1.0 + pct\n+ 1.0 - pct")
    assert "AFFIRM_POS" in prompt and "REFUTE_NEG" in prompt and "CONFIRM_NEG" in prompt

    verdicts, viol = parse_zh02_verdicts("C1: CONFIRM_NEG\nC2: AFFIRM_POS\nOVERALL: PASS")
    assert verdicts == ["CONFIRM_NEG", "AFFIRM_POS"] and viol == 0

    c_weak = CandidatePatch("c1", "+++ b/a.py\n-x\n+y\n", repro_confirmed_failing_before=False)
    c_big = CandidatePatch(
        "c2",
        "+++ b/a.py\n-a\n+b\n-c\n+d\n-e\n+f\n",
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
        repo_tests_ran=True,
        repo_tests_passed=True,
    )
    c_clean = CandidatePatch(
        "c3",
        "+++ b/a.py\n-x\n+y\n",
        repro_confirmed_failing_before=True,
        repro_passed_after=True,
        repo_tests_ran=True,
        repo_tests_passed=True,
    )
    winner = arbitrate_candidates_gh06([c_weak, c_big, c_clean], "issue", spec)
    assert winner is not None and winner.candidate_id == "c3"


def test_end_to_end_khalil_swe_agent_loop(tmp_path: Path):
    repo = _make_mini_git_repo(tmp_path)
    scripted_turns = [
        # Turn 1: tries editing BEFORE reading -> must trigger AZ-01 TAWAQQUF block!
        '```tool\n{"tool": "apply_edit", "args": {"path": "calc/rates.py", "old_text": "1.0 + pct", "new_text": "1.0 - pct"}}\n```',
        # Turn 2: reads file properly
        '```tool\n{"tool": "read_file", "args": {"path": "calc/rates.py", "start_line": 1, "end_line": 20}}\n```',
        # Turn 3: ZH-01 Lawla reproducer (fails on base)
        '```tool\n{"tool": "run_reproducer", "args": {"code": "from calc.rates import compute_discount\\nassert compute_discount(100, 10) == 90.0"}}\n```',
        # Turn 4: applies surgical fix
        '```tool\n{"tool": "apply_edit", "args": {"path": "calc/rates.py", "old_text": "1.0 + pct", "new_text": "1.0 - pct"}}\n```',
        # Turn 5: ZH-01 Law reproducer (now passes!)
        '```tool\n{"tool": "run_reproducer", "args": {"code": "from calc.rates import compute_discount\\nassert compute_discount(100, 10) == 90.0"}}\n```',
        # Turn 6: runs existing repo tests
        '```tool\n{"tool": "run_tests", "args": {"command": "python3 -m pytest -q tests/test_rates.py"}}\n```',
        # Turn 7: finishes cleanly
        '<think>All tests pass.</think>\n```tool\n{"tool": "finish", "args": {"summary": "Fixed discount sign"}}\n```',
    ]
    idx = {"i": 0}

    def fake_llm(_msgs):
        out = scripted_turns[idx["i"]]
        idx["i"] += 1
        return out

    assert parse_tool_call('<think>ignored</think>\n```tool\n{"tool": "finish", "args": {}}\n```') == ("finish", {})
    agent = KhalilSWEAgent(repo, fake_llm, mode="khalil_swe", max_turns=10, preload_turn0=False)
    res = agent.run("`compute_discount` in `calc/rates.py` adds instead of subtracting discount.")
    assert res.finished_cleanly
    assert res.tawaqquf_blocks == 1
    assert res.repro_confirmed_failing is True
    assert res.repro_passed_after is True
    assert res.repo_tests_passed is True
    assert "-    return price * (1.0 + pct / 100.0)" in res.diff
    assert "+    return price * (1.0 - pct / 100.0)" in res.diff
    assert not (repo / "_khalil_repro.py").exists()


def test_v2_schema_coherence_pinned_cache_and_repo_test_lawla(tmp_path: Path):
    from khalil_swe.azhari_witness import check_dict_op_schema_coherence

    # 1. AZ-03 catches the exact `pow` (`base/exp` vs `left/right`) schema drift from stage23_live_ast_rk45_qata.py!
    buggy_ast_module = '''
def make_pow(a, b):
    return {"op": "pow", "base": a, "exp": b}

def eval_ast(node):
    op = node["op"]
    if op in {"add", "pow"}:
        return node["left"] + node["right"]
'''
    warns = check_dict_op_schema_coherence(buggy_ast_module)
    assert len(warns) >= 1 and "pow" in warns[0] and "left" in warns[0]

    # 2. Pinned witnessed code spans survive >6 turns of MB-01 compression!
    repo = _make_mini_git_repo(tmp_path)
    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=12)
    stack = ProtectedFrameStack("SYS", "ISSUE", "BRIEF", "LEADS", max_verbatim_recent_turns=2)
    obs_read = agent._tool_read_file({"path": "calc/rates.py", "start_line": 1, "end_line": 12}, stack=stack)
    assert "compute_discount" in obs_read
    for t_i in range(6):
        stack.push_turn(f"Turn {t_i}", f"Noise {t_i}")
    rendered = stack.render_messages()[1]["content"]
    assert "PINNED WITNESSED CODE SPANS [AZ-01]" in rendered
    assert "return price * (1.0 + pct / 100.0)" in rendered

    # 3. Pre-edit failing `run_tests` satisfies ZH-01 Lawlā, and post-edit passing `run_tests` satisfies Law!
    counters = {"tawaqquf_blocks": 0, "js05_blocks": 0, "jk03_rollbacks": 0, "repo_tests_ran": False, "repo_tests_passed": False}
    (repo / "tests" / "test_discount_bug.py").write_text(
        "from calc.rates import compute_discount\ndef test_ten_pct():\n    assert compute_discount(100.0, 10.0) == 90.0\n",
        encoding="utf-8",
    )
    out_fail = agent.execute_single_turn_tool("run_tests", {"command": "python3 -m pytest -q tests/test_discount_bug.py"}, stack, counters)
    assert agent.debugger.repro_confirmed_failing is True
    assert "LAWLA_CONFIRMED" in stack.repro_status

    out_edit = agent.execute_single_turn_tool(
        "apply_edit",
        {"path": "calc/rates.py", "old_text": "1.0 + pct", "new_text": "1.0 - pct"},
        stack,
        counters,
    )
    assert "[APPLIED]" in out_edit

    out_pass = agent.execute_single_turn_tool("run_tests", {"command": "python3 -m pytest -q tests/test_discount_bug.py"}, stack, counters)
    assert agent.debugger.repro_now_passing is True
    assert "MUSHĀFAHAH VERIFIED" in out_pass

    diff_out = agent.execute_single_turn_tool("git_diff", {}, stack, counters)
    assert "-    return price * (1.0 + pct / 100.0)" in diff_out


def test_v3_read_symbol_callers_batching_pacing_and_turn0_preload(tmp_path: Path):
    from khalil_swe.khalil_swe_agent import parse_tool_calls

    repo = _make_mini_git_repo(tmp_path)
    # Add a caller file & a large class file to test `find_callers` and large-class outline
    (repo / "calc" / "invoice.py").write_text(
        "from calc.rates import compute_discount\n\ndef total_price(p, d):\n    return compute_discount(p, d)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@t", "commit", "-q", "-m", "add invoice"],
        cwd=str(repo),
        check=True,
    )

    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=12)

    # 1. Turn-0 root frame auto-localizes, maps companion test command, AND preloads + witnesses `compute_discount`!
    _spec, stack = agent.build_khalil_root_frame(
        "Bug in `compute_discount` inside `calc/rates.py`: discount is added instead of subtracted."
    )
    root_msg = stack.render_messages()[1]["content"]
    assert "Companion Test Targets" in root_msg and "tests/test_rates.py" in root_msg
    assert "Turn-0 preloaded `symbol:compute_discount`" in root_msg
    assert agent.witness.has_read_file("calc/rates.py")

    # 2. `read_symbol` + `find_callers` + parallel read batching (3 calls in 1 turn!)
    batch_reply = '''<think>Inspecting symbol and callers together.</think>
```tool
[
  {"tool": "read_symbol", "args": {"path": "calc/rates.py", "symbol": "format_currency"}},
  {"tool": "find_callers", "args": {"symbol": "compute_discount"}},
  {"tool": "read_symbol", "args": {"path": "calc/rates.py", "symbol": "nonexistent_fn"}}
]
```'''
    calls = parse_tool_calls(batch_reply)
    assert len(calls) == 3
    counters = {"tawaqquf_blocks": 0, "js05_blocks": 0, "jk03_rollbacks": 0, "repo_tests_ran": False, "repo_tests_passed": False}
    fin, names, obs = agent.execute_turn_tools(calls, stack, counters)
    assert not fin and names == ["read_symbol", "find_callers", "read_symbol"]
    assert "def format_currency" in obs
    assert "calc/invoice.py:4:" in obs
    assert "Closest symbols in `calc/rates.py`" in obs
    assert stack.read_only_streak == 1

    # 3. JS-05 Turn Guard stops batching immediately after a single `apply_edit` (never stacks 2 edits in 1 turn!)
    two_edits = [
        ("apply_edit", {"path": "calc/rates.py", "old_text": "1.0 + pct", "new_text": "1.0 - pct"}),
        ("apply_edit", {"path": "calc/rates.py", "old_text": "1.0 - pct", "new_text": "1.0 - 2 * pct"}),
    ]
    fin2, names2, obs2 = agent.execute_turn_tools(two_edits, stack, counters)
    assert not fin2 and names2 == ["apply_edit"]
    assert "JS-05 TURN GUARD" in obs2
    assert "1.0 - pct" in (repo / "calc" / "rates.py").read_text(encoding="utf-8")
    assert stack.read_only_streak == 0

    # 4. Muḥāsaba deadline pacing & stall-breaker banners render cleanly
    stack.active_patch_files = []
    stack.current_turn = 10
    stack.max_turns = 12
    stack.repro_fail_streak = 2
    banner = stack.render_messages()[1]["content"]
    assert "DEADLINE ALERT — 3 TURNS LEFT" in banner
    assert "STALL BREAKER" in banner


def test_v3_polyglot_runner_hints_and_django_cmd_normalizer(tmp_path: Path):
    # Django path normalization
    dj = tmp_path / "dj_repo"
    (dj / "django").mkdir(parents=True)
    (dj / "tests").mkdir(parents=True)
    (dj / "tests" / "runtests.py").write_text("# stub\n", encoding="utf-8")
    dbg_dj = ZajjajiCounterfactualDebugger(dj, AzhariWitnessLedger(dj))
    assert dbg_dj.is_django_repo
    fixed = dbg_dj._normalize_django_test_cmd("python3 tests/runtests.py tests/migrations/test_writer.py")
    assert "migrations.test_writer" in fixed and "--parallel=1" in fixed
    fixed2 = dbg_dj._normalize_django_test_cmd("python3 tests/runtests.py tests/aggregation/tests.py -v 2")
    assert " aggregation " in f" {fixed2} " and "--parallel=1" in fixed2

    # Node/Vitest, Go, Rust runner auto-detection
    js = tmp_path / "js_repo"
    js.mkdir()
    (js / "package.json").write_text('{"scripts": {"test": "vitest run"}}', encoding="utf-8")
    assert "Vitest" in ZajjajiCounterfactualDebugger(js, AzhariWitnessLedger(js)).detect_repo_test_runner_hint()

    go = tmp_path / "go_repo"
    go.mkdir()
    (go / "go.mod").write_text("module example.com/app\n", encoding="utf-8")
    assert "go test" in ZajjajiCounterfactualDebugger(go, AzhariWitnessLedger(go)).detect_repo_test_runner_hint()

    rs = tmp_path / "rs_repo"
    rs.mkdir()
    (rs / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    assert "cargo test" in ZajjajiCounterfactualDebugger(rs, AzhariWitnessLedger(rs)).detect_repo_test_runner_hint()


def test_v35_mb03_asl_fm05_stem_zh04_and_jd02(tmp_path: Path):
    # 1. Duplicate repo/repo/ path normalization (fixes sympy/sympy/core/relational.py)
    sp = compile_issue_spec(
        'File "/home/user/sympy/sympy/core/relational.py", line 10\n'
        'ValueError: The Max/Min functions must have arguments.\n'
        'makemigrations --check fails on Min() and Max()'
    )
    assert "sympy/core/relational.py" in sp.mentioned_files
    assert "Min" in sp.mentioned_symbols and "Max" in sp.mentioned_symbols
    assert any("Max/Min" in m for m in sp.error_messages)
    assert "makemigrations" in sp.prose_keywords

    # 2. MB-03 parent-class expansion (`Child -> BaseAsl`) + FM-05 stem matching
    repo = tmp_path / "asl_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "_base_asl.py").write_text(
        "class PrintableAsl:\n    __slots__ = ()\n    def render(self):\n        return 'ok'\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "widget.py").write_text(
        "from ._base_asl import PrintableAsl\n\nclass FancyWidget(PrintableAsl):\n    pass\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "makemigrations.py").write_text("def handle_check():\n    return True\n", encoding="utf-8")

    idx = JawhariASTIndex(repo)
    sp_asl = compile_issue_spec("`FancyWidget` unexpectedly has `__dict__` instead of `__slots__`.")
    leads = [f for f, _, _ in idx.localize_for_spec(sp_asl, top_k=8)]
    assert "pkg/widget.py" in leads
    assert "pkg/_base_asl.py" in leads  # Recovered via MB-03 superclass expansion!

    sp_prose = compile_issue_spec("Running makemigrations with --check writes files unexpectedly.")
    leads_p = [f for f, _, _ in idx.localize_for_spec(sp_prose, top_k=4)]
    assert "pkg/makemigrations.py" in leads_p  # Recovered via FM-05 stem match!

    # 3. ZH-04 (Bal vs Lakin) & JD-02 (<3 identical consecutive tool breaker)
    stack = ProtectedFrameStack("SYS", "ISSUE", "BRIEF", "LEADS")
    stack.active_patch_files = ["pkg/widget.py"]
    stack.zh04_revision_mode = "BAL_PIVOT"
    stack.last_tool_sig = "run_reproducer"
    stack.same_tool_streak = 3
    msg = stack.render_messages()[1]["content"]
    assert "ZH-04 BAL — ABORT & PIVOT" in msg
    assert "JD-02 ANTI-REPETITION" in msg

    stack.zh04_revision_mode = "LAKIN_REFINE"
    msg2 = stack.render_messages()[1]["content"]
    assert "ZH-04 LĀKIN — SCOPED REFINEMENT" in msg2


def test_v36_test_immutability_and_prefinish_tawaqquf_audit(tmp_path: Path):
    repo = _make_mini_git_repo(tmp_path)
    agent = KhalilSWEAgent(repo, lambda _m: "", mode="khalil_swe", max_turns=12)
    _spec, stack = agent.build_khalil_root_frame("Bug in `compute_discount` inside `calc/rates.py`.")
    counters = {"tawaqquf_blocks": 0, "js05_blocks": 0, "jk03_rollbacks": 0, "repo_tests_ran": False, "repo_tests_passed": False}

    # 1. Test-suite immutability guard blocks editing `tests/test_rates.py`
    obs_test_edit = agent.execute_single_turn_tool(
        "apply_edit",
        {"path": "tests/test_rates.py", "old_text": "100", "new_text": "200"},
        stack,
        counters,
    )
    assert "TEST_SUITE_IMMUTABILITY_GUARD" in obs_test_edit
    assert counters["tawaqquf_blocks"] == 1

    # 2. Apply production edit without ever running `run_reproducer` -> first `finish` triggers one-shot AZ-01 pre-finish audit!
    obs_ok = agent.execute_single_turn_tool(
        "apply_edit",
        {"path": "calc/rates.py", "old_text": "1.0 + pct", "new_text": "1.0 - pct"},
        stack,
        counters,
    )
    assert "[APPLIED]" in obs_ok
    stack.current_turn = 4
    fin1, names1, out1 = agent.execute_turn_tools([("finish", {"summary": "done"})], stack, counters)
    assert fin1 is False and names1 == ["finish_audit"]
    assert "AZ-01 TAWAQQUF PRE-FINISH AUDIT" in out1

    # 3. Second `finish` always succeeds cleanly (zero deadlock!)
    fin2, names2, _ = agent.execute_turn_tools([("finish", {"summary": "done"})], stack, counters)
    assert fin2 is True and names2 == ["finish"]
