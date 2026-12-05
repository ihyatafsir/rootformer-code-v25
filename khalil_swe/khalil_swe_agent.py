#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
khalil_swe_agent.py
===================
Real-Repo Software Engineering Agent (v2) supporting BOTH:
  - **`khalil_swe` mode:** Full 7-principle `KhalilAlgoWorks` stack upgraded for zero-deadlock repo execution:
      * AK-02 + FS-01/03 (`spec_compiler.py`)
      * JW-02 + JW-03 (`jawhari_ast_index.py`)
      * AZ-01 + AZ-03 (`azhari_witness.py` — read quarantine + closest-verbatim hint + cross-function schema check)
      * MB-01 + AK-05 (`mubarrad_context.py` — lossless log compression + LRU pinned witnessed code spans)
      * ZH-01 + JS-05 + JK-03 (`zajjaji_debugger.py` — repo-aware Django/pytest *Lawlā* + anti-cascade + rollback)
      * ZH-02 + GH-06 (`polarity_arbiter.py` — 3-way *Balā/Naʿam* audit + execution-first patch arbitration)
      * Native-NWP (`reasoning_effort="medium"`) or Two-Phase *Qaṭʿ al-Waswasa* bounded thinking!
  - **`react_baseline` mode:** Clean apples-to-apples standard ReAct loop with identical core tools and
    turn budget (for honest head-to-head benchmarking!).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .azhari_witness import AzhariWitnessLedger
from .jawhari_ast_index import JawhariASTIndex
from .mubarrad_context import ProtectedFrameStack, compress_log_aman_al_labs
from .polarity_arbiter import CandidatePatch, arbitrate_candidates_gh06
from .spec_compiler import compile_issue_spec
from .zajjaji_debugger import ZajjajiCounterfactualDebugger


KHALIL_SYSTEM_PROMPT = """You are KhalilSWE v3, an elite autonomous software engineer fixing a real repository bug.
You operate strictly with verified tools — NEVER guess unseen file paths, line numbers, or API signatures.

PROTOCOL (Follow decisively — watch TURN BUDGET [MUḤĀSABA]!):
1. INSPECT FAST [AZ-01 + JW-02]:
   - Check PINNED WITNESSED CODE SPANS first (target symbols/tracebacks may ALREADY be loaded on Turn 0!).
   - Prefer `read_symbol` over paginating giant files with `read_file`, and `find_callers` to trace call sites!
   - You may batch up to 3 read-only calls (`read_symbol`, `read_file`, `search_repo`, `ast_outline`, `ast_lookup`, `find_callers`) as a JSON array in ONE turn!
2. REPRODUCE [ZH-01 Lawla]: Confirm the bug via EITHER:
   - `run_tests` using one of the companion test commands shown in the root frame (PREFERRED on Django/JS/Go/Rust), OR
   - a short `run_reproducer` script (PREFERRED on pure Python libraries like SymPy).
   NEVER spend >2 turns fighting reproducer setup — if setup fails twice, switch to `run_tests` or apply your fix directly!
3. PATCH [JS-05]: Apply ONE minimal, surgical `apply_edit` on a file you have ALREADY witnessed via `read_symbol`/`read_file` (copy exact indentation from PINNED WITNESSED CODE SPANS).
4. VERIFY [ZH-01 Law]: Immediately run `run_tests` (and/or `run_reproducer`) to confirm the bug flips FAIL -> PASS with zero regressions.
5. FINISH: Once verified and `git_diff` is clean, IMMEDIATELY call `finish`!

OUTPUT FORMAT:
Emit a ```tool ... ``` fence containing ONE JSON tool object (or a JSON array of up to 3 read-only tool objects):
```tool
{"tool": "<name>", "args": {...}}
```

AVAILABLE TOOLS:
- `read_symbol`: {"path": "rel/path.py", "symbol": "ClassName.method_name"}  (FASTEST — reads full method/class + witnesses it!)
- `find_callers`: {"symbol": "method_or_func_name", "exclude_file": ""}     (finds call sites + test usages across repo)
- `read_file`: {"path": "rel/path.py", "start_line": 1, "end_line": 140}
- `search_repo`: {"pattern": "regex or text", "subdir": ""}
- `ast_outline`: {"path": "rel/path.py"}
- `ast_lookup`: {"symbol": "ClassName.method", "return_type": "", "exception_name": ""}
- `run_reproducer`: {"code": "python script asserting expected behavior; exits non-zero on bug"}
- `apply_edit`: {"path": "rel/path.py", "old_text": "exact verbatim lines", "new_text": "replacement lines"}
- `run_tests`: {"command": "test command (e.g. pytest / django runtests.py / npm test / go test)"}
- `git_diff`: {}
- `revert_file`: {"path": "rel/path.py"}
- `finish`: {"summary": "brief root cause and verification summary"}
"""

REACT_BASELINE_SYSTEM_PROMPT = """You are a software engineer fixing a bug in a Python repository.
Emit exactly ONE JSON tool call inside a ```tool ... ``` fence per turn:
```tool
{"tool": "<name>", "args": {...}}
```

AVAILABLE TOOLS:
- `read_file`: {"path": "rel/path.py", "start_line": 1, "end_line": 120}
- `search_repo`: {"pattern": "regex or text", "subdir": ""}
- `apply_edit`: {"path": "rel/path.py", "old_text": "exact verbatim lines", "new_text": "replacement lines"}
- `run_tests`: {"command": "shell command to run tests or python reproducer"}
- `git_diff`: {}
- `revert_file`: {"path": "rel/path.py"}
- `finish`: {"summary": "brief summary of fix"}
"""


_TOOL_FENCE_RE = re.compile(r"```(?:tool|json)\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)
_READ_ONLY_TOOLS = frozenset({"read_file", "read_symbol", "search_repo", "ast_outline", "ast_lookup", "find_callers", "git_diff"})


def _extract_calls_from_json_obj(obj: Any) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
        args = obj.get("args", {})
        out.append((obj["tool"].strip(), args if isinstance(args, dict) else {}))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and isinstance(item.get("tool"), str):
                args = item.get("args", {})
                out.append((item["tool"].strip(), args if isinstance(args, dict) else {}))
    return out


def parse_tool_calls(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Extracts one OR multiple structured JSON tool calls (supports single JSON object,
    JSON array `[...]`, or multiple ```tool ... ``` fences) after stripping `<think>...</think>`.
    """
    txt = raw_text or ""
    if "</think>" in txt:
        txt = txt.rsplit("</think>", 1)[-1]

    calls: List[Tuple[str, Dict[str, Any]]] = []
    for m in _TOOL_FENCE_RE.finditer(txt):
        try:
            obj = json.loads(m.group(1))
            calls.extend(_extract_calls_from_json_obj(obj))
        except Exception:
            continue
    if calls:
        return calls

    if '"tool"' in txt:
        idx = 0
        n = len(txt)
        while idx < n:
            if txt[idx] not in "{[":
                idx += 1
                continue
            open_ch = txt[idx]
            close_ch = "}" if open_ch == "{" else "]"
            depth = 0
            in_str = False
            esc = False
            for j in range(idx, n):
                ch = txt[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == open_ch:
                        depth += 1
                    elif ch == close_ch:
                        depth -= 1
                        if depth == 0:
                            try:
                                parsed = _extract_calls_from_json_obj(json.loads(txt[idx : j + 1]))
                                if parsed:
                                    calls.extend(parsed)
                                    idx = j
                                    break
                            except Exception:
                                pass
                            break
            idx += 1
    return calls


def parse_tool_call(raw_text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Backward-compatible single-call parser returning the first parsed tool call."""
    calls = parse_tool_calls(raw_text)
    return calls[0] if calls else None


@dataclass
class AgentRunResult:
    mode: str
    diff: str
    turns_used: int
    finished_cleanly: bool
    repro_confirmed_failing: bool
    repro_passed_after: bool
    repo_tests_ran: bool
    repo_tests_passed: bool
    tawaqquf_blocks: int
    js05_blocks: int
    jk03_rollbacks: int
    trace: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0


class OpenAICompatClient:
    """
    Zero-dependency model-agnostic HTTP client for vLLM / Ollama / LM Studio / OpenAI / OpenRouter
    supporting `auto`, `fast`, `native`, and Two-Phase `qata` reasoning modes.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        use_qata: bool = False,
        reasoning_mode: str = "auto",
        qata_think_budget: int = 900,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("KHALIL_API_KEY") or "EMPTY"
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.reasoning_mode = "qata" if use_qata else reasoning_mode
        self.use_qata = (self.reasoning_mode == "qata")
        self.qata_think_budget = qata_think_budget
        self._supports_chat_template_kwargs = True

    def _endpoint(self, suffix: str) -> str:
        if self.base_url.endswith("/v1") and suffix.startswith("/v1"):
            return self.base_url + suffix[3:]
        return self.base_url + suffix

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        import urllib.error

        send_payload = dict(payload)
        if not self._supports_chat_template_kwargs:
            send_payload.pop("chat_template_kwargs", None)
        req = urllib.request.Request(
            self._endpoint(endpoint),
            data=json.dumps(send_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 422) and "chat_template_kwargs" in send_payload:
                self._supports_chat_template_kwargs = False
                send_payload.pop("chat_template_kwargs", None)
                req2 = urllib.request.Request(
                    self._endpoint(endpoint),
                    data=json.dumps(send_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(req2, timeout=240) as resp2:
                    return json.loads(resp2.read().decode("utf-8"))
            raise

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        if self.reasoning_mode in ("fast", "auto"):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            }
            if self.reasoning_mode == "fast":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            data = self._post("/v1/chat/completions", payload)
            return data["choices"][0]["message"].get("content", "") or ""

        if self.reasoning_mode == "native":
            data = self._post(
                "/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": max(self.max_tokens, self.qata_think_budget + 768),
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
                },
            )
            return data["choices"][0]["message"].get("content", "") or ""

        p1 = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.4,
                "top_p": 0.95,
                "max_tokens": self.qata_think_budget,
                "stop": ["</think>"],
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
            },
        )
        ch1 = p1["choices"][0]
        think_txt = (ch1["message"].get("reasoning_content") or ch1["message"].get("content") or "").strip()
        if "```tool" in (ch1["message"].get("content") or ""):
            return ch1["message"]["content"]

        p2_msgs = list(messages) + [
            {
                "role": "user",
                "content": (
                    "[QAṬʿ AL-WASWASA — THOUGHT CLOSED]\n"
                    "Based on your reasoning below, immediately emit a valid ```tool JSON call now.\n"
                    f"Reasoning summary:\n{think_txt[-1600:]}"
                ),
            }
        ]
        p2 = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": p2_msgs,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return p2["choices"][0]["message"].get("content", "") or ""


class KhalilSWEAgent:
    """Executes bounded multi-turn repo repair in either `khalil_swe` (v3) or `react_baseline` mode."""

    def __init__(
        self,
        repo_root: Path,
        chat_fn: Callable[[List[Dict[str, str]]], str],
        mode: str = "khalil_swe",
        python_exe: str = "python3",
        max_turns: int = 16,
        preload_turn0: bool = True,
        extra_env: Optional[Dict[str, str]] = None,
    ):
        assert mode in ("khalil_swe", "react_baseline")
        self.repo_root = Path(repo_root).resolve()
        self.chat_fn = chat_fn
        self.mode = mode
        self.python_exe = python_exe
        self.max_turns = max_turns
        self.preload_turn0 = preload_turn0
        self.witness = AzhariWitnessLedger(self.repo_root)
        self.ast_index = JawhariASTIndex(self.repo_root)
        self.debugger = ZajjajiCounterfactualDebugger(self.repo_root, self.witness, python_exe=python_exe, extra_env=extra_env)

    def build_khalil_root_frame(self, problem_statement: str) -> Tuple[Any, ProtectedFrameStack]:
        """
        Turn-0 zero-leakage localization + companion test discovery + automatic witnessing of top target symbols!
        Shared identically by `KhalilSWEAgent.run` and batched GPU evaluation (`eval_swebench_vllm_gpu.py`).
        """
        spec = compile_issue_spec(problem_statement)
        leads = self.ast_index.localize_for_spec(spec, top_k=8)
        lead_lines = ["[JW-02 Localized Repo Files (CPU AST + Traceback)]"]
        for fp, sc, why in leads:
            lead_lines.append(f"  - {fp} (score={sc}: {why})")
        if len(lead_lines) == 1:
            lead_lines.append("  (none auto-localized; use `search_repo`)")

        rel_tests = self.ast_index.find_related_tests([fp for fp, _, _ in leads], spec, top_k=5)
        test_lines: List[str] = []
        if rel_tests:
            test_lines.append("[JW-02 Companion Test Targets (Ready to run via `run_tests`)]")
            for tf, cmd in rel_tests:
                test_lines.append(f"  - {tf}  =>  `{cmd}`")

        stack = ProtectedFrameStack(
            system_prompt=KHALIL_SYSTEM_PROMPT,
            issue_statement=problem_statement,
            compiled_brief=spec.to_compact_brief(),
            localization_leads="\n".join(lead_lines),
            related_tests_hint="\n".join(test_lines),
            repo_runner_hint=self.debugger.detect_repo_test_runner_hint(),
            max_turns=self.max_turns,
        )

        # Turn-0 Auto-Witness Preloader: load top 1-2 explicit symbol/traceback spans from clean base commit!
        if self.preload_turn0:
            for rp, s_ln, e_ln, lbl, raw_code in self.ast_index.preload_target_symbol_spans(leads, spec, max_snippets=2):
                self.witness.record_read(rp, s_ln, e_ln)
                stack.record_witnessed_snippet(
                    f"{rp}:{s_ln}-{e_ln}",
                    f"[{rp} L{s_ln}-L{e_ln} (Turn-0 preloaded `{lbl}`; exact verbatim text for `old_text`)]\n```python\n{raw_code}\n```",
                )
        return spec, stack

    def _tool_read_file(self, args: Dict[str, Any], stack: Optional[ProtectedFrameStack] = None) -> str:
        rel = str(args.get("path", "")).strip().lstrip("./")
        start = max(1, int(args.get("start_line", 1)))
        end = min(start + 179, max(start, int(args.get("end_line", start + 139))))
        full = (self.repo_root / rel).resolve()
        try:
            full.relative_to(self.repo_root)
        except ValueError:
            return f"ERROR: path outside repo: {rel}"
        if not full.is_file():
            return f"ERROR: file not found: {rel}"
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        s_idx = min(start, max(1, total))
        e_idx = min(end, total)
        self.witness.record_read(rel, s_idx, e_idx)
        body = [f"{ln:5d} | {lines[ln - 1]}" for ln in range(s_idx, e_idx + 1)]
        rendered = f"[FILE {rel} L{s_idx}-L{e_idx} of {total}]\n" + "\n".join(body)
        if stack is not None:
            raw_snippet = "\n".join(lines[s_idx - 1 : e_idx])
            stack.record_witnessed_snippet(
                f"{rel}:{s_idx}-{e_idx}",
                f"[{rel} L{s_idx}-L{e_idx} (exact verbatim text for `old_text`)]\n```python\n{raw_snippet}\n```",
            )
        return rendered

    def _tool_read_symbol(self, args: Dict[str, Any], stack: Optional[ProtectedFrameStack] = None) -> str:
        """
        KhalilSWE v3: Jumps directly to an exact class/method/function body via AST in 1 turn,
        witnesses the full line range in `AzhariWitnessLedger`, and pins exact verbatim text!
        """
        rel = str(args.get("path", "")).strip().lstrip("./").replace("\\", "/")
        sym = str(args.get("symbol", "")).strip()
        if not rel or not sym:
            return "ERROR: `read_symbol` requires both `path` and `symbol` (e.g. `ClassName.method_name`)."
        full = (self.repo_root / rel).resolve()
        try:
            full.relative_to(self.repo_root)
        except ValueError:
            return f"ERROR: path outside repo: {rel}"
        if not full.is_file():
            return f"ERROR: file not found: {rel}"

        rec = self.ast_index.find_symbol_in_file(rel, sym)
        if rec is None:
            sugg = self.ast_index.suggest_symbols_in_file(rel, sym, limit=8)
            if not sugg:
                return f"Symbol `{sym}` not found in `{rel}` (and no AST symbols parsed)."
            hint_lines = [f"Symbol `{sym}` not found in `{rel}`. Closest symbols in `{rel}`:"]
            for s in sugg:
                hint_lines.append(f"  - `{s.qualname}` (L{s.lineno}-L{s.end_lineno}): {s.signature}")
            return "\n".join(hint_lines)

        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        span_len = rec.end_lineno - rec.lineno + 1

        if rec.kind == "class" and span_len > 165:
            s_idx = max(1, rec.lineno)
            e_idx = min(total, rec.lineno + 55)
            self.witness.record_read(rel, s_idx, e_idx)
            body = [f"{ln:5d} | {lines[ln - 1]}" for ln in range(s_idx, e_idx + 1)]
            methods = [
                r for r in self.ast_index.records
                if r.rel_path == rel and r.kind == "method" and r.qualname.startswith(rec.name + ".")
            ]
            methods.sort(key=lambda r: r.lineno)
            m_lines = [f"  - `{m.qualname}` (L{m.lineno}-L{m.end_lineno}): {m.signature}" for m in methods[:50]]
            if stack is not None:
                stack.record_witnessed_snippet(
                    f"{rel}:{rec.qualname}",
                    f"[{rel} `{rec.qualname}` header L{s_idx}-L{e_idx}]\n```python\n" + "\n".join(lines[s_idx - 1 : e_idx]) + "\n```",
                )
            return (
                f"[SYMBOL {rel}::{rec.qualname} (large class L{rec.lineno}-L{rec.end_lineno}, {span_len} lines)]\n"
                + "\n".join(body)
                + "\n\n[Class Methods — call `read_symbol` on any specific method]:\n"
                + ("\n".join(m_lines) if m_lines else "  (no methods)")
            )

        s_idx = max(1, rec.lineno - 2)
        e_idx = min(total, min(rec.end_lineno + 2, s_idx + 179))
        self.witness.record_read(rel, s_idx, e_idx)
        body = [f"{ln:5d} | {lines[ln - 1]}" for ln in range(s_idx, e_idx + 1)]
        if stack is not None:
            raw_snippet = "\n".join(lines[s_idx - 1 : e_idx])
            stack.record_witnessed_snippet(
                f"{rel}:{rec.qualname}",
                f"[{rel} `{rec.qualname}` L{s_idx}-L{e_idx} (exact verbatim text for `old_text`)]\n```python\n{raw_snippet}\n```",
            )
        trunc_note = f" (truncated at 180 lines; full symbol ends at L{rec.end_lineno})" if e_idx < rec.end_lineno else ""
        return f"[SYMBOL {rel}::{rec.qualname} L{s_idx}-L{e_idx} of {total}{trunc_note}]\n" + "\n".join(body)

    def _tool_find_callers(self, args: Dict[str, Any]) -> str:
        sym = str(args.get("symbol", "")).strip()
        ex_f = str(args.get("exclude_file", "")).strip()
        if not sym:
            return "ERROR: `find_callers` requires `symbol`."
        hits = self.ast_index.find_callers(sym, exclude_file=ex_f, limit=16)
        if not hits:
            return f"No callers found for `{sym}`."
        out = [f"[CALLERS of `{sym}` ({len(hits)} sites)]"]
        for fp, ln, snippet in hits:
            self.witness.record_search_hit(fp)
            out.append(f"  {fp}:{ln}: {snippet}")
        return "\n".join(out)

    def _tool_search_repo(self, args: Dict[str, Any]) -> str:
        pat = str(args.get("pattern", "")).strip()
        subdir = str(args.get("subdir", "")).strip().lstrip("./")
        if not pat:
            return "ERROR: empty pattern"
        target = (self.repo_root / subdir).resolve() if subdir else self.repo_root
        try:
            target.relative_to(self.repo_root)
        except ValueError:
            return "ERROR: subdir outside repo"
        cp = subprocess.run(
            ["git", "grep", "-n", "-I", "-E", pat, "--", subdir or "."],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            timeout=25,
        )
        lines = [ln for ln in cp.stdout.splitlines() if ln.strip()][:50]
        for ln in lines:
            fp = ln.split(":", 1)[0]
            self.witness.record_search_hit(fp)
        if not lines:
            return f"No matches for `{pat}` in `{subdir or '.'}`."
        return f"[SEARCH `{pat}` ({len(lines)} hits shown)]\n" + "\n".join(lines)

    def _tool_ast_outline(self, args: Dict[str, Any]) -> str:
        rel = str(args.get("path", "")).strip().lstrip("./")
        return self.ast_index.file_outline(rel)

    def _tool_ast_lookup(self, args: Dict[str, Any]) -> str:
        sym = str(args.get("symbol", "")).strip()
        ret = str(args.get("return_type", "")).strip()
        exc = str(args.get("exception_name", "")).strip()
        hits = []
        if sym:
            hits.extend(self.ast_index.lookup_symbol(sym, limit=8))
        if ret or exc:
            hits.extend(self.ast_index.lookup_by_output_contract(return_type=ret, exception_name=exc, limit=8))
        if not hits:
            return f"No AST hits in indexed files for symbol={sym!r} return_type={ret!r} exc={exc!r}."
        out = ["[JW-02 AST Lookup Hits]"]
        seen = set()
        for r in hits:
            k = (r.rel_path, r.lineno, r.qualname)
            if k in seen:
                continue
            seen.add(k)
            out.append(f"  {r.rel_path}:L{r.lineno}-L{r.end_lineno} | {r.qualname} -> {r.signature}")
        return "\n".join(out[:14])

    def execute_single_turn_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        stack: Optional[ProtectedFrameStack],
        counters: Dict[str, Any],
    ) -> str:
        """Shared single-tool dispatcher used by both `KhalilSWEAgent.run` and batched vLLM lockstep."""
        if tool_name == "read_file":
            return self._tool_read_file(args, stack=stack if self.mode == "khalil_swe" else None)
        if tool_name == "read_symbol" and self.mode == "khalil_swe":
            return self._tool_read_symbol(args, stack=stack)
        if tool_name == "find_callers" and self.mode == "khalil_swe":
            return self._tool_find_callers(args)
        if tool_name == "search_repo":
            return self._tool_search_repo(args)
        if tool_name == "ast_outline" and self.mode == "khalil_swe":
            return self._tool_ast_outline(args)
        if tool_name == "ast_lookup" and self.mode == "khalil_swe":
            return self._tool_ast_lookup(args)
        if tool_name == "git_diff":
            d = self.debugger.get_clean_git_diff()
            return d[:3000] if d.strip() else "(git diff is empty — no files modified yet)"
        if tool_name == "revert_file":
            return self.debugger.revert_file(str(args.get("path", "")))
        if tool_name == "run_reproducer" and self.mode == "khalil_swe":
            code = str(args.get("code", ""))
            rc, out, status = self.debugger.run_reproducer(code)
            if stack is not None:
                stack.repro_status = status
                stack.repro_confirmed_failing = self.debugger.repro_confirmed_failing
                if self.debugger.repro_confirmed_failing or rc == 0:
                    stack.repro_fail_streak = 0
                else:
                    stack.repro_fail_streak += 1
                # ZH-04 (Bal vs Lakin) post-edit revision update
                if self.debugger.active_modified_files():
                    if rc == 0:
                        stack.post_edit_fail_streak = 0
                        stack.zh04_revision_mode = "NONE"
                    else:
                        stack.post_edit_fail_streak += 1
                        if stack.post_edit_fail_streak >= 2 and not self.debugger.repro_now_passing:
                            stack.zh04_revision_mode = "BAL_PIVOT"
            nudge = ""
            if rc == 0 and self.debugger.active_modified_files():
                nudge = "\n[NEXT]: Reproducer passed on your patch! Run targeted `run_tests` (or `finish` if repo tests already passed)."
            return f"[{status} | exit={rc}]\n{compress_log_aman_al_labs(out, max_chars=2200)}{nudge}"
        if tool_name == "apply_edit":
            rel = str(args.get("path", ""))
            old_t = str(args.get("old_text", ""))
            new_t = str(args.get("new_text", ""))
            if self.mode == "khalil_swe":
                rp_chk = rel.strip().lstrip("./").replace("\\", "/")
                if self.ast_index._is_test_path(rp_chk):
                    counters["tawaqquf_blocks"] += 1
                    return (
                        f"[TEST_SUITE_IMMUTABILITY_GUARD]: Do NOT edit existing test file `{rp_chk}`! "
                        "Keep your git diff strictly in production source code so it never conflicts with official "
                        "test patches. Verify the new bug/edge cases with `run_reproducer` (outside git diff) and "
                        "check regressions with `run_tests`!"
                    )
                res = self.debugger.apply_guarded_edit(rel, old_t, new_t, enforce_js05=True, auto_check_locked_tests=True)
                if res.status in ("TAWAQQUF_QUARANTINE", "AMBIGUOUS_MATCH", "SYNTAX_ERROR"):
                    counters["tawaqquf_blocks"] += 1
                elif res.status == "JS05_ANTI_CASCADE_BLOCK":
                    counters["js05_blocks"] += 1
                elif res.status == "JK03_MONOTONIC_ROLLBACK":
                    counters["jk03_rollbacks"] += 1
                    if stack is not None:
                        stack.zh04_revision_mode = "BAL_PIVOT"
                elif res.applied and stack is not None:
                    stack.repro_fail_streak = 0
                    stack.post_edit_fail_streak = 0
                    stack.zh04_revision_mode = "NONE"
                    rp = rel.strip().lstrip("./").replace("\\", "/")
                    full = (self.repo_root / rp).resolve()
                    if full.is_file():
                        updated_txt = full.read_text(encoding="utf-8", errors="replace")
                        pos = updated_txt.find(new_t)
                        if pos >= 0:
                            s_ln = max(1, updated_txt[:pos].count("\n") - 4)
                            all_lns = updated_txt.splitlines()
                            e_ln = min(len(all_lns), s_ln + new_t.count("\n") + 12)
                            stack.record_witnessed_snippet(
                                f"{rp}:post_edit",
                                f"[{rp} L{s_ln}-L{e_ln} (post-edit verbatim)]\n```python\n"
                                + "\n".join(all_lns[s_ln - 1 : e_ln])
                                + "\n```",
                            )
                return f"[{res.status}] {res.message}"
            else:
                full = (self.repo_root / rel.strip().lstrip("./")).resolve()
                try:
                    full.relative_to(self.repo_root)
                    if not full.is_file():
                        return f"ERROR: file not found: {rel}"
                    txt = full.read_text(encoding="utf-8", errors="replace")
                    if old_t not in txt:
                        return f"ERROR: old_text not found in {rel}"
                    full.write_text(txt.replace(old_t, new_t, 1), encoding="utf-8")
                    return f"Applied edit to {rel}."
                except Exception as e:
                    return f"ERROR: {e}"
        if tool_name == "run_tests":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return "ERROR: empty command"
            rc, out = self.debugger.run_test_command(cmd, lock_on_pass=(self.mode == "khalil_swe"))
            counters["repo_tests_ran"] = True
            counters["repo_tests_passed"] = (rc == 0)
            if stack is not None:
                stack.repro_confirmed_failing = self.debugger.repro_confirmed_failing
                stack.repro_fail_streak = 0
                if self.debugger.repro_now_passing and rc == 0:
                    stack.post_edit_fail_streak = 0
                    stack.zh04_revision_mode = "NONE"
                    stack.repro_status = "LAW_CONFIRMED_REPO_TESTS_NOW_PASSING (Ready to call `finish` if diff is clean!)"
                elif self.debugger.active_modified_files() and rc != 0:
                    stack.post_edit_fail_streak += 1
                    if self.debugger.repro_now_passing:
                        stack.zh04_revision_mode = "LAKIN_REFINE"
                    elif stack.post_edit_fail_streak >= 2:
                        stack.zh04_revision_mode = "BAL_PIVOT"
                elif self.debugger.repro_confirmed_failing and not self.debugger.active_modified_files():
                    stack.repro_status = "LAWLA_CONFIRMED_VIA_REPO_TESTS (Bug observed failing — now apply surgical `apply_edit`!)"
            nudge = ""
            if rc == 0 and self.debugger.active_modified_files() and self.mode == "khalil_swe":
                if self.debugger.repro_now_passing:
                    nudge = "\n[MUSHĀFAHAH VERIFIED]: Bug flipped FAIL -> PASS and repo tests passed! Review `git_diff` and call `finish` now."
                else:
                    nudge = (
                        "\n[EXISTING TESTS PASSED — VERIFY NEW BEHAVIOR]: Existing repo tests passed (0 regressions), "
                        "but you have NOT yet run a targeted `run_reproducer` exercising the EXACT bug/edge cases from "
                        "the issue. Run ONE concise `run_reproducer` checking every requirement + edge case before calling `finish`."
                    )
            body = compress_log_aman_al_labs(out, max_chars=2400) if self.mode == "khalil_swe" else out[-2800:]
            return f"[exit={rc}]\n{body}{nudge}"
        return f"ERROR: unknown tool `{tool_name}`"

    def execute_turn_tools(
        self,
        calls: List[Tuple[str, Dict[str, Any]]],
        stack: Optional[ProtectedFrameStack],
        counters: Dict[str, Any],
        max_read_batch: int = 3,
    ) -> Tuple[bool, List[str], str]:
        """
        KhalilSWE v3 Safe Multi-Tool Turn Executor:
          - Executes up to `max_read_batch` (3) read-only inspection calls in ONE turn (3x faster navigation!).
          - Enforces strict JS-05 safety: executes at most ONE mutating/execution call (`apply_edit`,
            `run_tests`, `run_reproducer`, `revert_file`) per turn, stopping immediately after it.
          - Updates `stack.read_only_streak` for Muḥāsaba turn-budget pacing.
        Returns `(finished_flag, executed_tool_names, combined_observation_str)`.
        """
        if not calls:
            return False, [], "FORMAT ERROR: Emit a valid ```tool JSON call."

        if self.mode != "khalil_swe":
            t_name, t_args = calls[0]
            if t_name == "finish":
                return True, ["finish"], ""
            return False, [t_name], self.execute_single_turn_tool(t_name, t_args, stack, counters)

        executed_names: List[str] = []
        outputs: List[str] = []
        read_count = 0
        did_action = False

        for t_name, t_args in calls:
            if t_name == "finish":
                # AZ-01 Tawaqquf One-Shot Pre-Finish Audit: if agent edited code and tries to finish
                # without EVER running a targeted reproducer (`repro_attempts == 0` and not `repro_now_passing`)
                # while >= 2 turns remain, ask once for a targeted `run_reproducer` check of the exact issue!
                if (
                    self.debugger.active_modified_files()
                    and not self.debugger.repro_now_passing
                    and self.debugger.repro_attempts == 0
                    and stack is not None
                    and (stack.max_turns - stack.current_turn) >= 2
                    and counters.get("finish_tawaqquf_checked", 0) == 0
                ):
                    counters["finish_tawaqquf_checked"] = 1
                    executed_names.append("finish_audit")
                    outputs.append(
                        "[AZ-01 TAWAQQUF PRE-FINISH AUDIT]: Hold on! Existing tests passed, but you have NOT yet run "
                        "`run_reproducer` to directly verify the EXACT bug scenario and edge cases described in the issue. "
                        "Run ONE short `run_reproducer` asserting all requirements (including edge cases) — once verified, "
                        "call `finish` next turn!"
                    )
                    did_action = True
                    break
                executed_names.append("finish")
                return True, executed_names, "\n\n".join(outputs)

            if t_name in _READ_ONLY_TOOLS:
                if read_count >= max_read_batch:
                    outputs.append(f"[BATCH LIMIT]: Skipped extra read `{t_name}` (max {max_read_batch} reads/turn).")
                    break
                read_count += 1
                executed_names.append(t_name)
                obs_i = self.execute_single_turn_tool(t_name, t_args, stack, counters)
                outputs.append(f"--- Tool `{t_name}` ---\n{obs_i}" if len(calls) > 1 else obs_i)
            else:
                executed_names.append(t_name)
                did_action = True
                obs_i = self.execute_single_turn_tool(t_name, t_args, stack, counters)
                outputs.append(f"--- Tool `{t_name}` ---\n{obs_i}" if len(calls) > 1 else obs_i)
                if len(calls) > len(executed_names):
                    outputs.append("[JS-05 TURN GUARD]: Stopped batch after mutating/execution tool; verify output next turn.")
                break

        if stack is not None:
            if did_action:
                stack.read_only_streak = 0
            else:
                stack.read_only_streak += 1
            # JD-02 (<3 identical consecutive tool-class breaker)
            turn_sig = "+".join(executed_names) if executed_names else ""
            if turn_sig and turn_sig == stack.last_tool_sig:
                stack.same_tool_streak += 1
            else:
                stack.last_tool_sig = turn_sig
                stack.same_tool_streak = 1 if turn_sig else 0
            if "revert_file" in executed_names:
                stack.post_edit_fail_streak = 0
                stack.zh04_revision_mode = "NONE"

        return False, executed_names, "\n\n".join(outputs)

    def run(self, problem_statement: str) -> AgentRunResult:
        t0 = time.time()
        counters: Dict[str, Any] = {
            "tawaqquf_blocks": 0,
            "js05_blocks": 0,
            "jk03_rollbacks": 0,
            "repo_tests_ran": False,
            "repo_tests_passed": False,
        }
        finished_cleanly = False
        trace: List[Dict[str, Any]] = []

        if self.mode == "khalil_swe":
            _spec, stack = self.build_khalil_root_frame(problem_statement)
            plain_msgs: List[Dict[str, str]] = []
        else:
            stack = None
            plain_msgs = [
                {"role": "system", "content": REACT_BASELINE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Fix the following GitHub issue in this repository:\n\n{problem_statement}"},
            ]

        for turn in range(1, self.max_turns + 1):
            if self.mode == "khalil_swe" and stack is not None:
                stack.current_turn = turn
                stack.active_patch_files = self.debugger.active_modified_files()
                msgs = stack.render_messages()
            else:
                msgs = plain_msgs

            raw_reply = self.chat_fn(msgs)
            calls = parse_tool_calls(raw_reply)
            if not calls:
                obs = "FORMAT ERROR: Emit a valid JSON tool call (or array of up to 3 read-only calls) inside ```tool ... ``` fences."
                trace.append({"turn": turn, "tool": "PARSE_ERROR", "obs": obs})
                if self.mode == "khalil_swe" and stack is not None:
                    stack.push_turn(raw_reply, obs)
                else:
                    plain_msgs.append({"role": "assistant", "content": raw_reply})
                    plain_msgs.append({"role": "user", "content": obs})
                continue

            fin, exec_names, obs = self.execute_turn_tools(calls, stack, counters)
            if fin:
                finished_cleanly = True
                trace.append({"turn": turn, "tool": "finish", "tools": exec_names})
                break

            trace.append(
                {
                    "turn": turn,
                    "tool": exec_names[0] if len(exec_names) == 1 else "+".join(exec_names),
                    "tools": exec_names,
                    "obs_preview": obs[:320],
                }
            )
            if self.mode == "khalil_swe" and stack is not None:
                stack.push_turn(raw_reply, obs)
            else:
                plain_msgs.append({"role": "assistant", "content": raw_reply})
                plain_msgs.append({"role": "user", "content": obs})

        self.debugger.cleanup_scratch()
        diff = self.debugger.get_clean_git_diff()
        return AgentRunResult(
            mode=self.mode,
            diff=diff,
            turns_used=len(trace),
            finished_cleanly=finished_cleanly,
            repro_confirmed_failing=self.debugger.repro_confirmed_failing,
            repro_passed_after=self.debugger.repro_now_passing,
            repo_tests_ran=counters["repo_tests_ran"],
            repo_tests_passed=counters["repo_tests_passed"],
            tawaqquf_blocks=counters["tawaqquf_blocks"],
            js05_blocks=counters["js05_blocks"],
            jk03_rollbacks=counters["jk03_rollbacks"],
            trace=trace,
            elapsed_sec=round(time.time() - t0, 2),
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="KhalilSWE v3 — Model-Agnostic Real-Repo Autonomous Bug-Fix Agent")
    ap.add_argument("--repo", required=True, help="Path to local git repository")
    ap.add_argument("--issue", required=True, help="Issue description text or path to .txt/.md file")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible vLLM/Ollama/API URL")
    ap.add_argument("--api-key", default="", help="Bearer API key (or set OPENAI_API_KEY / KHALIL_API_KEY)")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--mode", default="khalil_swe", choices=["khalil_swe", "react_baseline"])
    ap.add_argument("--qata", action="store_true", help="Enable Two-Phase Qata al-Waswasa")
    ap.add_argument("--reasoning-mode", default="auto", choices=["auto", "fast", "native", "qata"])
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--dry-run-localize", action="store_true", help="CPU-only Turn-0 localization + test mapping + symbol preload (no LLM call)")
    ap.add_argument("--out-patch", default="", help="Optional file path to save the verified unified git diff")
    ap.add_argument("--json-report", default="", help="Optional file path to save full JSON telemetry report")
    args = ap.parse_args()

    issue_txt = Path(args.issue).read_text(encoding="utf-8") if Path(args.issue).is_file() else args.issue
    if args.dry_run_localize:
        agent = KhalilSWEAgent(Path(args.repo), lambda _m: "", mode="khalil_swe", max_turns=args.max_turns)
        _spec, stack = agent.build_khalil_root_frame(issue_txt)
        print(stack.render_messages()[1]["content"])
        return

    client = OpenAICompatClient(
        args.base_url,
        args.model,
        api_key=args.api_key,
        use_qata=args.qata,
        reasoning_mode=args.reasoning_mode,
    )
    agent = KhalilSWEAgent(Path(args.repo), client, mode=args.mode, max_turns=args.max_turns)
    res = agent.run(issue_txt)
    summary = {k: v for k, v in res.__dict__.items() if k != "trace"}
    print(json.dumps(summary, indent=2))
    if args.out_patch and res.diff:
        Path(args.out_patch).write_text(res.diff, encoding="utf-8")
    if args.json_report:
        Path(args.json_report).write_text(json.dumps(res.__dict__, indent=2), encoding="utf-8")
    if res.diff:
        print("\n=== GENERATED PATCH ===\n" + res.diff)


if __name__ == "__main__":
    main()
