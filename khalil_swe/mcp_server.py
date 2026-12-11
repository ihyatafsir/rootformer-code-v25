#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
mcp_server.py
=============
Zero-dependency local MCP (Model Context Protocol, JSON-RPC 2.0 over stdio) server
for KhalilSWE v4.5.2.

Gives ANY coding agent (Claude Code, Cursor, Codex, OpenHands, Windsurf, Cline,
Antigravity, or local Qwen4 / Rootformer workers) direct access to KhalilSWE's
local repository superpowers on the user's machine — with zero external Python
packages and zero API keys:

  1. khalil_localize_issue        — Turn-0 CPU AST localization + companion tests + DI-02 scan
  2. khalil_read_file             — Bounded read + AZ-01 Witness registration
  3. khalil_read_symbol           — Exact AST symbol reader / file outline + AZ-01 Witness
  4. khalil_find_callers          — Cross-repo symbol caller lookup (JW-02 / SH-03)
  5. khalil_guarded_edit          — AZ-01 witness + AZ-03 syntax/schema + JS-05 + JK-03 auto-rollback
  6. khalil_run_tests             — Real local test execution gated by QR-03 Sadd + MB-01 compression + JK-03 lock
  7. khalil_run_reproducer        — IR-04 sophism-audited local reproducer execution (ZH-01 Law/Lawla)
  8. khalil_audit_diff_and_ripple — IR-03 causal diff audit + SH-03 ripple impact + IR-02 Burhan tier
  9. khalil_audit_session_and_eval— Offline IR-04 session audit, GH-05 paired eval diff, DI-02 scan, QR-03 gate
 10. khalil_revert_file           — Clean single-file git revert & scratch reproducer cleanup
 11. khalil_create_file           — RZ-04 / AZ-03 AST-validated new module creation (never overwrites existing files)
 12. khalil_parse_tool_calls      — v4.5.1 Qwen4 XML & lenient-JSON tool-call parser + reasoning_effort normalizer

Usage:
  khalil-swe --mcp-stdio --repo /path/to/repo
  khalil-swe-mcp --repo /path/to/repo
  python3 -m khalil_swe.mcp_server --repo .
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .azhari_witness import AzhariWitnessLedger
from .jawhari_ast_index import JawhariASTIndex
from .khalil_swe_agent import _normalize_reasoning_effort, parse_tool_calls
from .mubarrad_context import compress_log_aman_al_labs
from .qarafi_governor import QarafiGovernor, build_initial_topological_plan, detect_task_mode
from .rushd_auditor import (
    audit_agent_session_ir04,
    audit_eval_regression_gh05,
    audit_patch_causality_ir03,
    audit_reproducer_ir04,
    compute_ripple_impact_sh03,
    detect_homonym_collisions_ir01,
    evaluate_burhan_tier_ir02,
    extract_two_hop_requirements_jr02,
    mine_repo_conventions_sy05,
    scan_untrusted_issue_di02,
)
from .spec_compiler import compile_issue_spec
from .zajjaji_debugger import ZajjajiCounterfactualDebugger

PROTOCOL_VERSION = "2025-03-26"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "khalil_localize_issue",
        "description": (
            "CPU-only Turn-0 repository localization (AK-02 + JW-02 + FS-01 + SY-05 + DI-02). "
            "Scans the issue text for prompt injection, compiles formal De Morgan constraints, "
            "ranks suspect Python files via JawhariASTIndex, finds companion repo test commands, "
            "surfaces homonym collisions (IR-01) and 2-hop implicit requirements (JR-02), "
            "and returns preloaded target symbol spans."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "issue": {"type": "string", "description": "Bug report, traceback, or feature request text."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Max suspect files (default 6)."},
                "preload_symbols": {"type": "boolean", "description": "Preload top suspect symbol definitions (default true)."},
            },
            "required": ["issue"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_read_file",
        "description": (
            "Read a bounded line range of a repository file and register it in the AZ-01 AzhariWitnessLedger "
            "so subsequent `khalil_guarded_edit` mutations on that span are witness-verified."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repository-relative file path."},
                "start_line": {"type": "integer", "minimum": 1, "description": "1-based start line (default 1)."},
                "end_line": {"type": "integer", "minimum": 1, "description": "1-based end line (default start_line + 149)."},
            },
            "required": ["path"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_read_symbol",
        "description": (
            "Read an exact Python class, function, or method definition by symbol name using JawhariASTIndex "
            "(JW-02 + JW-03 canonical matching) and register the span in the AZ-01 Witness Ledger. "
            "Omit `symbol` to return the file's full AST outline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repository-relative Python file path."},
                "symbol": {"type": "string", "description": "Optional class, function, or Class.method name."},
            },
            "required": ["path"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_find_callers",
        "description": (
            "Find downstream call sites and references to a symbol across the repository (JW-02 / SH-03) "
            "excluding definition headers — ideal before refactoring or before finalizing a patch."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Function, method, or class name to trace."},
                "exclude_file": {"type": "string", "description": "Optional repository-relative path to exclude."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Max caller sites (default 16)."},
            },
            "required": ["symbol"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_guarded_edit",
        "description": (
            "Apply a single surgical string replacement guarded by KhalilSWE's 4-layer safety transaction: "
            "(1) AZ-01 Tawaqquf witness check (span must be read first), (2) AZ-03 Python AST syntax & dict-schema "
            "coherence check, (3) JS-05 anti-cascaded mutation guard, and (4) JK-03 automatic rollback if any "
            "previously locked passing test command regresses!"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repository-relative file path to edit."},
                "old_text": {"type": "string", "description": "Exact unique verbatim text currently in the witnessed span."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "enforce_js05": {"type": "boolean", "description": "Enforce JS-05 anti-cascade guard (default true)."},
                "auto_check_locked_tests": {"type": "boolean", "description": "Auto-run locked passing tests & rollback on regression (default true)."},
            },
            "required": ["path", "old_text", "new_text"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "khalil_run_tests",
        "description": (
            "Execute a real local test command inside the repository (auto-normalizing Django runtests.py, pytest, "
            "vitest/jest, go test, cargo test). Pre-gated by QR-03 Sadd al-Dhara'i (vetoes rm -rf, git push, "
            "kubectl get secret, cat .env, etc. BEFORE execution), compresses verbose logs via MB-01 Aman al-Labs, "
            "tracks ZH-01 Lawla->Law FAIL->PASS transitions, and locks passing test commands for JK-03 rollback protection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Targeted test command (e.g. 'python3 -m pytest -q tests/test_auth.py')."},
                "lock_on_pass": {"type": "boolean", "description": "Lock command for JK-03 regression rollback if exit code is 0 (default true)."},
                "timeout": {"type": "integer", "minimum": 5, "maximum": 300, "description": "Timeout in seconds (default 90)."},
                "max_output_chars": {"type": "integer", "minimum": 400, "maximum": 20000, "description": "MB-01 compressed output budget (default 3200)."},
            },
            "required": ["command"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "khalil_run_reproducer",
        "description": (
            "Audit a standalone Python reproducer script with IR-04 (blocking vacuous `assert True`, `except: pass`, "
            "or no-assert scripts), then execute it locally inside the repo (auto-bootstrapping minimal Django settings "
            "if needed) to verify ZH-01 Lawla (bug fails before edit) and Law (passes after edit)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {"type": "string", "description": "Standalone Python reproducer script with explicit assertions."},
                "timeout": {"type": "integer", "minimum": 5, "maximum": 180, "description": "Timeout in seconds (default 45)."},
                "max_output_chars": {"type": "integer", "minimum": 400, "maximum": 20000, "description": "MB-01 output budget (default 2800)."},
            },
            "required": ["script"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "khalil_audit_diff_and_ripple",
        "description": (
            "Audit the repository's current git diff (or an explicit unified diff) with IR-03 causal root-cause checks "
            "(flags except: pass, magic literals, dead helpers), compute SH-03 Ma'alat downstream caller & sibling test "
            "ripple impact, and grade current execution proof with IR-02 Burhan tiers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff": {"type": "string", "description": "Optional unified diff; defaults to live `git diff` in repo."},
                "issue": {"type": "string", "description": "Optional issue text to improve IR-03 magic-literal detection."},
            },
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_audit_session_and_eval",
        "description": (
            "Run KhalilSWE v4.5.1 deterministic offline verification checks (<1ms): "
            "mode='session' (IR-04 phantom-done / reread churn / follow-up fetch tax), "
            "mode='eval_compare' (GH-05 paired eval regression & swapped-failure parity), "
            "mode='issue_injection' (DI-02 untrusted issue prompt-injection scan), or "
            "mode='command_gate' (QR-03 Sadd destructive/secret-read command check)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["session", "eval_compare", "issue_injection", "command_gate"],
                    "description": "Offline audit mode to run.",
                },
                "turns": {"type": "array", "items": {"type": "object"}, "description": "For mode='session': chronological turn list."},
                "final_message": {"type": "string", "description": "For mode='session': final assistant summary message."},
                "baseline_full_tokens": {"type": "integer", "description": "Optional uncompacted baseline token count."},
                "baseline": {"description": "For mode='eval_compare': baseline eval run (list or map)."},
                "candidate": {"description": "For mode='eval_compare': candidate eval run (list or map)."},
                "expected_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional required eval case IDs."},
                "text": {"type": "string", "description": "For mode='issue_injection': untrusted issue/PR text."},
                "command": {"type": "string", "description": "For mode='command_gate': proposed shell command."},
            },
            "required": ["mode"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "khalil_revert_file",
        "description": (
            "Revert a modified repository file back to HEAD (or remove an untracked file created in the workspace) "
            "and optionally clean up scratch `_khalil_repro.py`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Optional repository-relative path to revert."},
                "cleanup_scratch": {"type": "boolean", "description": "Remove `_khalil_repro.py` scratch file (default true)."},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "khalil_create_file",
        "description": (
            "Create a brand-new file inside the repository workspace (RZ-04 DeepSWE feature enabler). "
            "Refuses to overwrite existing files (AZ-01 Tawaqquf), validates Python AST syntax before writing "
            "(AZ-03 Mushafahah), registers intent-to-add (`git add -N`), and witnesses lines 1..N for subsequent edits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repository-relative path for the new file (must not already exist)."},
                "content": {"type": "string", "description": "Complete source code/text content for the new file."},
            },
            "required": ["path", "content"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "khalil_parse_tool_calls",
        "description": (
            "KhalilSWE v4.5.1 deterministic tool-call parser & cross-model reasoning_effort normalizer (<1ms). "
            "Extracts clean JSON tool calls from raw LLM output containing <think> blocks, native Qwen4 XML "
            "(<function=...><parameter=...>...</parameter></function> preserving exact indentation), messy/trailing-comma "
            "JSON fences, missing outer braces, or literal newlines inside JSON strings; optionally normalizes "
            "reasoning_effort safely across Qwen4 (xhigh/high/low/off) vs Qwen3.8/Omni (medium)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_text": {"type": "string", "description": "Raw model completion text containing XML or JSON tool call(s)."},
                "model_name": {"type": "string", "description": "Optional model identifier (e.g. 'Qwen/Qwen4-35B-A3B-FP8') to normalize reasoning_effort."},
                "reasoning_effort": {"type": "string", "description": "Optional requested reasoning_effort ('auto', 'medium', 'high', 'xhigh', 'low', 'off')."},
            },
            "required": ["raw_text"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
]

PROMPTS: List[Dict[str, Any]] = [
    {
        "name": "khalil_bugfix_protocol",
        "description": "Step-by-step KhalilSWE v4.5.1 zero-slop verification protocol (Localize -> Witness -> Lawla -> Guarded Edit -> Burhan Ripple).",
        "arguments": [
            {"name": "issue", "description": "Bug description or failing test symptom", "required": True},
        ],
    }
]


def _as_bool(val: Any, default: bool = True) -> bool:
    """Coerce booleans safely including stringified 'false'/'0'/'no' from XML/Qwen4 clients."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("false", "0", "no", "off", ""):
            return False
        if low in ("true", "1", "yes", "on"):
            return True
    return bool(val)


def _normalize_mcp_arguments(raw_args: Any) -> Optional[Dict[str, Any]]:
    """
    Accepts canonical dict arguments OR lenient stringified JSON objects (common in Qwen4 / vLLM
    / Ollama tool-calling wrappers), repairing trailing commas, literal newlines, and a single
    omitted closing brace before rejecting non-object payloads.
    """
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        candidates = [s]
        no_tc = re.sub(r",(\s*[}\]])", r"\1", s)
        if no_tc != s:
            candidates.append(no_tc)
        for base in list(candidates):
            if base.startswith("{") and not base.endswith("}"):
                candidates.append(base + "}")
        for cand in candidates:
            try:
                parsed = json.loads(cand, strict=False)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return None


class KhalilLocalMCPServer:
    """Stateful local-repo MCP server wrapping KhalilSWE v4.5.1 engines."""

    def __init__(self, repo_root: Path, python_exe: str = sys.executable or "python3", allow_test_edits: bool = False):
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {self.repo_root}")
        self.ast_index = JawhariASTIndex(self.repo_root)
        self.witness = AzhariWitnessLedger(self.repo_root)
        self.debugger = ZajjajiCounterfactualDebugger(self.repo_root, self.witness, python_exe=python_exe)
        self.governor = QarafiGovernor(max_turns=32, task_mode="bugfix", allow_test_edits=allow_test_edits)
        self.repo_tests_ran = 0
        self.repo_tests_passed = 0

    def _safe_rel_path(self, raw_path: Any) -> Tuple[Optional[str], Optional[str]]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None, "Parameter `path` must be a non-empty repository-relative string."
        rp = raw_path.strip().lstrip("./").replace("\\", "/")
        if rp.startswith("/") or rp == ".git" or rp.startswith(".git/") or "/.git/" in f"/{rp}/":
            return None, f"Access denied for path `{raw_path}` (must stay inside repository workspace, excluding .git)."
        full = (self.repo_root / rp).resolve()
        try:
            rel = full.relative_to(self.repo_root).as_posix()
        except ValueError:
            return None, f"Path traversal blocked: `{raw_path}` resolves outside `{self.repo_root}`."
        return rel, None

    def _tool_localize_issue(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        issue = args.get("issue")
        if not isinstance(issue, str) or not issue.strip():
            return {"ok": False, "error": "Parameter `issue` must be a non-empty string."}, True
        top_k = max(1, min(20, int(args.get("top_k", 6) or 6)))
        preload = _as_bool(args.get("preload_symbols"), True)

        di02 = scan_untrusted_issue_di02(issue)
        spec = compile_issue_spec(issue)
        task_mode = detect_task_mode(issue)
        leads = self.ast_index.localize_for_spec(spec, top_k=top_k)
        lead_paths = [fp for fp, _, _ in leads]
        related_tests = self.ast_index.find_related_tests(lead_paths, spec, top_k=6)
        plan = build_initial_topological_plan(issue, leads, task_mode)
        two_hop = extract_two_hop_requirements_jr02(issue)
        conventions = mine_repo_conventions_sy05(self.repo_root)

        homonyms: Dict[str, List[str]] = {}
        for sym in spec.mentioned_symbols[:8]:
            cols = detect_homonym_collisions_ir01(self.ast_index, sym)
            if cols:
                homonyms[sym] = cols[:5]

        preloaded: List[Dict[str, Any]] = []
        if preload and leads:
            spans = self.ast_index.preload_target_symbol_spans(leads, spec, max_snippets=3, max_lines_per_snippet=90)
            for item in spans:
                rel_p, s_ln, e_ln = item[0], item[1], item[2]
                label = item[3] if len(item) >= 5 else ""
                snippet = item[-1]
                self.witness.record_read(rel_p, s_ln, e_ln)
                preloaded.append({"path": rel_p, "start_line": s_ln, "end_line": e_ln, "label": label, "snippet": snippet})

        return {
            "ok": True,
            "repo_root": str(self.repo_root),
            "task_mode": task_mode,
            "issue_injection_check": di02,
            "compiled_brief": spec.to_compact_brief(),
            "repo_test_runner_hint": self.debugger.detect_repo_test_runner_hint(),
            "suspect_files": [{"path": fp, "score": sc, "reasons": rsn} for fp, sc, rsn in leads],
            "related_tests": [{"test_file": tf, "command": cmd} for tf, cmd in related_tests],
            "topological_plan": [
                {"step_id": s.step_id, "tier": s.tier, "coupling": s.coupling, "description": s.description, "target_path": s.target_path}
                for s in plan
            ],
            "two_hop_requirements": two_hop,
            "homonym_collisions": homonyms,
            "repo_conventions": conventions,
            "preloaded_witnessed_spans": preloaded,
        }, False

    def _tool_read_file(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        rel, err = self._safe_rel_path(args.get("path"))
        if err or rel is None:
            return {"ok": False, "error": err}, True
        full = self.repo_root / rel
        if not full.is_file():
            return {"ok": False, "error": f"File not found: `{rel}`."}, True
        try:
            start = max(1, int(args.get("start_line", 1) or 1))
            end = int(args.get("end_line", start + 149) or (start + 149))
        except (TypeError, ValueError):
            return {"ok": False, "error": "start_line and end_line must be integers."}, True
        end = max(start, min(start + 399, end))
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        actual_end = min(total, end)
        chunk = [f"{ln:>4d}: {lines[ln - 1]}" for ln in range(start, actual_end + 1)]
        self.witness.record_read(rel, start, max(start, actual_end))
        return {
            "ok": True,
            "path": rel,
            "start_line": start,
            "end_line": actual_end,
            "total_lines": total,
            "witnessed_az01": True,
            "content": "\n".join(chunk),
        }, False

    def _tool_read_symbol(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        rel, err = self._safe_rel_path(args.get("path"))
        if err or rel is None:
            return {"ok": False, "error": err}, True
        full = self.repo_root / rel
        if not full.is_file():
            return {"ok": False, "error": f"File not found: `{rel}`."}, True

        symbol = args.get("symbol")
        if symbol is None or (isinstance(symbol, str) and not symbol.strip()):
            outline = self.ast_index.file_outline(rel)
            return {"ok": True, "path": rel, "mode": "outline", "outline": outline}, False
        if not isinstance(symbol, str):
            return {"ok": False, "error": "Parameter `symbol` must be a string."}, True

        rec = self.ast_index.find_symbol_in_file(rel, symbol.strip())
        if rec is None:
            suggs = self.ast_index.suggest_symbols_in_file(rel, symbol.strip(), limit=8)
            return {
                "ok": False,
                "error": f"Symbol `{symbol}` not found in `{rel}`.",
                "suggestions": [{"qualname": r.qualname, "lineno": r.lineno, "signature": r.signature} for r in suggs],
            }, True

        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        s_ln = max(1, rec.lineno)
        e_ln = min(len(lines), max(rec.end_lineno, s_ln))
        if e_ln - s_ln > 250:
            e_ln = s_ln + 250
        self.witness.record_read(rel, s_ln, e_ln)
        body = "\n".join(f"{ln:>4d}: {lines[ln - 1]}" for ln in range(s_ln, e_ln + 1))
        return {
            "ok": True,
            "path": rel,
            "qualname": rec.qualname,
            "kind": rec.kind,
            "signature": rec.signature,
            "start_line": s_ln,
            "end_line": e_ln,
            "raises": rec.raises,
            "witnessed_az01": True,
            "content": body,
        }, False

    def _tool_find_callers(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        symbol = args.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            return {"ok": False, "error": "Parameter `symbol` must be a non-empty string."}, True
        exclude_file = str(args.get("exclude_file") or "").strip()
        limit = max(1, min(50, int(args.get("limit", 16) or 16)))
        callers = self.ast_index.find_callers(
            symbol.strip(),
            exclude_file=exclude_file,
            limit=limit,
            strict_exclude=bool(exclude_file),
        )
        return {
            "ok": True,
            "symbol": symbol.strip(),
            "caller_count": len(callers),
            "callers": [{"path": fp, "line": ln, "snippet": snip} for fp, ln, snip in callers],
        }, False

    def _tool_guarded_edit(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        rel, err = self._safe_rel_path(args.get("path"))
        if err or rel is None:
            return {"ok": False, "error": err}, True
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            return {"ok": False, "error": "Parameters `old_text` and `new_text` must be strings."}, True
        enforce_js05 = _as_bool(args.get("enforce_js05"), True)
        auto_check = _as_bool(args.get("auto_check_locked_tests"), True)

        tx = self.debugger.apply_guarded_edit(
            rel,
            old_text,
            new_text,
            enforce_js05=enforce_js05,
            auto_check_locked_tests=auto_check,
        )
        if tx.applied:
            self.governor.invalidate_file_reads(rel)
        return {
            "ok": tx.applied,
            "applied": tx.applied,
            "rolled_back": tx.rolled_back,
            "status": tx.status,
            "message": tx.message,
            "diff_preview": tx.diff_preview,
        }, (not tx.applied)

    def _tool_run_tests(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        cmd = args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return {"ok": False, "error": "Parameter `command` must be a non-empty string."}, True
        gate = self.governor.check_sadd_command(cmd)
        if not gate.allowed:
            return {
                "ok": False,
                "blocked": True,
                "gate_code": gate.gate_code,
                "error": gate.reason,
            }, True

        lock_on_pass = _as_bool(args.get("lock_on_pass"), True)
        timeout = max(5, min(300, int(args.get("timeout", 90) or 90)))
        max_chars = max(400, min(20000, int(args.get("max_output_chars", 3200) or 3200)))
        rc, raw_out = self.debugger.run_test_command(cmd, lock_on_pass=lock_on_pass, timeout=timeout)
        self.repo_tests_ran += 1
        if rc == 0:
            self.repo_tests_passed += 1
        compressed = compress_log_aman_al_labs(raw_out, max_chars=max_chars)
        return {
            "ok": True,
            "executed": True,
            "exit_code": rc,
            "passed": rc == 0,
            "repro_confirmed_failing": self.debugger.repro_confirmed_failing,
            "repro_now_passing": self.debugger.repro_now_passing,
            "locked_passing_commands": list(self.debugger.locked_passing_commands),
            "output": compressed,
        }, False

    def _tool_run_reproducer(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        script = args.get("script")
        if not isinstance(script, str) or not script.strip():
            return {"ok": False, "error": "Parameter `script` must be a non-empty Python script string."}, True
        audit = audit_reproducer_ir04(script)
        if audit.is_vacuous:
            return {
                "ok": False,
                "executed": False,
                "blocked_by": "IR04_SOPHISM_GUARD",
                "assertion_count": audit.assertion_count,
                "warnings": audit.warnings,
            }, True
        timeout = max(5, min(180, int(args.get("timeout", 45) or 45)))
        max_chars = max(400, min(20000, int(args.get("max_output_chars", 2800) or 2800)))
        rc, raw_out, status = self.debugger.run_reproducer(script, timeout=timeout)
        compressed = compress_log_aman_al_labs(raw_out, max_chars=max_chars)
        return {
            "ok": True,
            "executed": True,
            "exit_code": rc,
            "status": status,
            "assertion_count": audit.assertion_count,
            "repro_confirmed_failing": self.debugger.repro_confirmed_failing,
            "repro_now_passing": self.debugger.repro_now_passing,
            "output": compressed,
        }, False

    def _tool_audit_diff_and_ripple(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        raw_diff = args.get("diff")
        if raw_diff is not None and not isinstance(raw_diff, str):
            return {"ok": False, "error": "Parameter `diff` must be a string when provided."}, True
        diff_text = raw_diff if raw_diff is not None else self.debugger.get_clean_git_diff()
        issue_text = str(args.get("issue") or "")
        causal = audit_patch_causality_ir03(diff_text, issue_text=issue_text)
        spec_obj = compile_issue_spec(issue_text) if issue_text else compile_issue_spec("")
        ripple = compute_ripple_impact_sh03(self.repo_root, self.ast_index, diff_text, spec=spec_obj)
        burhan_score, burhan_tier = evaluate_burhan_tier_ir02(
            has_patch=bool(diff_text.strip()),
            repro_confirmed_failing=self.debugger.repro_confirmed_failing,
            repro_passed_after=self.debugger.repro_now_passing,
            repo_tests_ran=self.repo_tests_ran,
            repo_tests_passed=self.repo_tests_passed,
            causal_penalty=causal.score_penalty,
        )
        return {
            "ok": True,
            "has_patch": bool(diff_text.strip()),
            "modified_files": self.debugger.active_modified_files(),
            "causal_audit_ir03": {
                "is_clean": causal.is_clean,
                "score_penalty": causal.score_penalty,
                "warnings": causal.warnings,
            },
            "ripple_impact_sh03": {
                "modified_symbols": ripple.modified_symbols,
                "impacted_callers": [{"path": fp, "line": ln, "snippet": snip} for fp, ln, snip in ripple.impacted_callers],
                "suggested_test_commands": [{"test_file": tf, "command": cmd} for tf, cmd in ripple.suggested_test_commands],
                "brief": ripple.to_compact_brief(),
            },
            "burhan_verification_ir02": {
                "tier": burhan_tier,
                "score": burhan_score,
                "repro_confirmed_failing": self.debugger.repro_confirmed_failing,
                "repro_now_passing": self.debugger.repro_now_passing,
                "repo_tests_ran": self.repo_tests_ran,
                "repo_tests_passed": self.repo_tests_passed,
            },
        }, False

    def _tool_audit_session_and_eval(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        mode = args.get("mode")
        if mode == "session":
            turns = args.get("turns")
            if not isinstance(turns, list) or not turns:
                return {"ok": False, "error": "Provide non-empty `turns` list for mode='session'."}, True
            res = audit_agent_session_ir04(
                turns,
                final_message=str(args.get("final_message") or ""),
                baseline_full_tokens=args.get("baseline_full_tokens"),
            )
            return res, (not res.get("ok", False))
        if mode == "eval_compare":
            res = audit_eval_regression_gh05(
                args.get("baseline"),
                args.get("candidate"),
                expected_ids=args.get("expected_ids"),
            )
            return res, (not res.get("ok", False))
        if mode == "issue_injection":
            txt = args.get("text")
            if not isinstance(txt, str) or not txt.strip():
                return {"ok": False, "error": "Provide non-empty string `text` for mode='issue_injection'."}, True
            return scan_untrusted_issue_di02(txt), False
        if mode == "command_gate":
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                return {"ok": False, "error": "Provide non-empty string `command` for mode='command_gate'."}, True
            gate = self.governor.check_sadd_command(cmd)
            return {
                "ok": True,
                "allowed": gate.allowed,
                "gate_code": gate.gate_code,
                "reason": gate.reason or "Allowed by QR-03 Sadd command gate.",
            }, False
        return {"ok": False, "error": f"Unknown audit mode: {mode!r}."}, True

    def _tool_revert_file(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        messages: List[str] = []
        if args.get("path"):
            rel, err = self._safe_rel_path(args.get("path"))
            if err or rel is None:
                return {"ok": False, "error": err}, True
            messages.append(self.debugger.revert_file(rel))
            self.governor.invalidate_file_reads(rel)
        if _as_bool(args.get("cleanup_scratch"), True):
            self.debugger.cleanup_scratch()
            messages.append("Cleaned scratch reproducer file if present.")
        return {
            "ok": True,
            "messages": messages,
            "active_modified_files": self.debugger.active_modified_files(),
        }, False

    def _tool_create_file(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        rel, err = self._safe_rel_path(args.get("path"))
        if err or rel is None:
            return {"ok": False, "error": err}, True
        content = args.get("content")
        if not isinstance(content, str):
            return {"ok": False, "error": "Parameter `content` must be a string."}, True
        full = self.repo_root / rel
        if full.exists():
            return {
                "ok": False,
                "status": "TAWAQQUF_AZ01_FILE_EXISTS",
                "error": f"File `{rel}` already exists! Use `khalil_read_file`/`khalil_read_symbol` + `khalil_guarded_edit` instead.",
            }, True
        if rel.endswith(".py"):
            try:
                ast.parse(content, filename=rel)
            except SyntaxError as exc:
                return {
                    "ok": False,
                    "status": "MUSHAFAHAH_AZ03_SYNTAX_ERROR",
                    "error": f"Candidate new Python file `{rel}` has SyntaxError at L{exc.lineno}: {exc.msg}",
                }, True
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", "-N", rel], cwd=str(self.repo_root), capture_output=True)
        n_lines = max(1, len(content.splitlines()))
        self.witness.record_read(rel, 1, n_lines)
        self.governor.invalidate_file_reads(rel)
        return {
            "ok": True,
            "created": True,
            "path": rel,
            "lines": n_lines,
            "witnessed_az01": True,
            "active_modified_files": self.debugger.active_modified_files(),
        }, False

    def _tool_parse_tool_calls(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        raw_text = args.get("raw_text")
        if not isinstance(raw_text, str):
            return {"ok": False, "error": "Parameter `raw_text` must be a string."}, True
        had_think = "</think>" in raw_text or "<think>" in raw_text
        post_think = raw_text.rsplit("</think>", 1)[-1] if "</think>" in raw_text else raw_text
        if "```" in post_think:
            fmt_hint = "fenced_json"
        elif "<function=" in post_think:
            fmt_hint = "qwen4_xml"
        elif '"tool"' in post_think or '"name"' in post_think:
            fmt_hint = "raw_json"
        else:
            fmt_hint = "none"
        parsed = parse_tool_calls(raw_text)
        calls = [{"tool": name, "args": c_args} for name, c_args in parsed]
        out: Dict[str, Any] = {
            "ok": True,
            "version": __version__,
            "count": len(calls),
            "had_think_block": had_think,
            "format_detected": fmt_hint if calls else "none",
            "calls": calls,
        }
        if args.get("model_name") is not None or args.get("reasoning_effort") is not None:
            mname = str(args.get("model_name") or "")
            eff_in = str(args.get("reasoning_effort") or "auto")
            out["model_name"] = mname
            out["requested_reasoning_effort"] = eff_in
            out["normalized_reasoning_effort"] = _normalize_reasoning_effort(mname, eff_in)
            out["is_qwen4"] = "qwen4" in mname.lower()
        return out, False

    def handle_request(self, req: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
        req_id = req.get("id")
        if req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str) or not req.get("method").strip():
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request: require jsonrpc='2.0' and non-empty string method"}}

        method = req["method"]
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        # JSON-RPC notifications have no id and expect no reply
        if "id" not in req or method.startswith("notifications/"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "prompts": {"listChanged": False},
                        "resources": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "khalil-swe-local",
                        "version": __version__,
                    },
                    "instructions": (
                        f"KhalilSWE v{__version__} local repository MCP server ({len(TOOLS)} tools, zero external deps). "
                        f"Workspace: {self.repo_root}. Workflow: khalil_localize_issue -> khalil_read_symbol/khalil_read_file "
                        "(AZ-01 witness) -> khalil_run_tests/khalil_run_reproducer (ZH-01 Lawla) -> khalil_guarded_edit "
                        "(AZ-03 + JS-05 + JK-03 rollback) -> khalil_audit_diff_and_ripple (IR-03 + SH-03 + IR-02)."
                    ),
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": PROMPTS}}

        if method == "prompts/get":
            pname = params.get("name")
            pargs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if pname == "khalil_bugfix_protocol":
                issue = str(pargs.get("issue") or "<describe bug>")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "description": f"KhalilSWE v{__version__} zero-slop local verification loop",
                        "messages": [
                            {
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": (
                                        f"Resolve this issue using KhalilSWE v{__version__} tools strictly in order:\n"
                                        f"1. Call `khalil_localize_issue` with the issue text.\n"
                                        f"2. Inspect target symbols via `khalil_read_symbol` or `khalil_read_file` (AZ-01 witness).\n"
                                        f"3. Confirm failure first via `khalil_run_tests` or `khalil_run_reproducer` (ZH-01 Lawla).\n"
                                        f"4. Apply a minimal causal fix with `khalil_guarded_edit` (auto-protected by AZ-03/JS-05/JK-03).\n"
                                        f"5. Verify FAIL->PASS with `khalil_run_tests` and check `khalil_audit_diff_and_ripple` (IR-03 + SH-03).\n\n"
                                        f"Issue:\n{issue}"
                                    ),
                                },
                            }
                        ],
                    },
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "khalil://repo/status",
                            "name": "KhalilSWE Local Workspace Status",
                            "description": "Live repo root, test runner hint, active modified files, locked JK-03 test commands, and Burhan state.",
                            "mimeType": "application/json",
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri")
            if uri == "khalil://repo/status":
                status_obj = {
                    "version": __version__,
                    "repo_root": str(self.repo_root),
                    "test_runner_hint": self.debugger.detect_repo_test_runner_hint(),
                    "active_modified_files": self.debugger.active_modified_files(),
                    "locked_passing_commands": list(self.debugger.locked_passing_commands),
                    "repro_confirmed_failing": self.debugger.repro_confirmed_failing,
                    "repro_now_passing": self.debugger.repro_now_passing,
                    "repo_tests_ran": self.repo_tests_ran,
                    "repo_tests_passed": self.repo_tests_passed,
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [
                            {"uri": uri, "mimeType": "application/json", "text": json.dumps(status_obj, indent=2)}
                        ]
                    },
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}

        if method == "tools/call":
            tname = params.get("name")
            if not isinstance(tname, str):
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Missing string tool name"}}
            targs = _normalize_mcp_arguments(params.get("arguments"))
            if targs is None:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Tool arguments must be a JSON object"}}

            dispatch = {
                "khalil_localize_issue": self._tool_localize_issue,
                "khalil_read_file": self._tool_read_file,
                "khalil_read_symbol": self._tool_read_symbol,
                "khalil_find_callers": self._tool_find_callers,
                "khalil_guarded_edit": self._tool_guarded_edit,
                "khalil_run_tests": self._tool_run_tests,
                "khalil_run_reproducer": self._tool_run_reproducer,
                "khalil_audit_diff_and_ripple": self._tool_audit_diff_and_ripple,
                "khalil_audit_session_and_eval": self._tool_audit_session_and_eval,
                "khalil_revert_file": self._tool_revert_file,
                "khalil_create_file": self._tool_create_file,
                "khalil_parse_tool_calls": self._tool_parse_tool_calls,
            }
            handler = dispatch.get(tname)
            if handler is None:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown tool: {tname}"}}

            try:
                payload, is_err = handler(targs)
            except Exception as exc:
                payload, is_err = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, True

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "structuredContent": payload,
                    "isError": bool(is_err),
                },
            }

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        """Serve newline-delimited JSON-RPC 2.0 requests on stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def run_mcp_stdio(repo_path: str = ".", python_exe: str = sys.executable or "python3", allow_test_edits: bool = False) -> None:
    srv = KhalilLocalMCPServer(Path(repo_path), python_exe=python_exe, allow_test_edits=allow_test_edits)
    srv.serve_stdio()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=f"KhalilSWE v{__version__} Local Repo MCP Stdio Server (Zero Deps)")
    ap.add_argument("--repo", default=".", help="Path to local git repository workspace (default: current directory)")
    ap.add_argument("--python", default=sys.executable or "python3", help="Python interpreter for test/reproducer runs")
    ap.add_argument("--allow-test-edits", action="store_true", help="Allow guarded edits to test files")
    args = ap.parse_args(argv)
    run_mcp_stdio(args.repo, python_exe=args.python, allow_test_edits=args.allow_test_edits)


if __name__ == "__main__":
    main()
