#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
azhari_witness.py
=================
Implements:
  - **AZ-01** (Al-Azharī, *Tahdhīb al-Lughah* L613–616): Single-Source Corroboration Quarantine (*Tawaqquf*).
    Tracks every file path, line range, and symbol actually witnessed via live repository tools; refuses
    blind edits to unread files or unverified code blocks (*tawaqquf*) until directly inspected.
    In v2, when `old_text` misses by whitespace/context, automatically locates and quotes the closest
    verbatim witnessed lines so the agent fixes `old_text` on the immediate next turn!
  - **AZ-03** (Al-Azharī, *Tahdhīb al-Lughah* L93–97): Primary Field Grounding (*Mushāfahah*) + Cross-Function
    Dict-Tag Schema Coherence — verifies syntax via `ast.parse` immediately before every edit AND detects
    cross-function tagged-dict key drift (e.g., constructing `{"op": "pow", "base": ..., "exp": ...}` in one
    function while reading `node["left"]` in another).
"""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class WitnessCheckResult:
    allowed: bool
    status: str         # "VERIFIED" | "TAWAQQUF_QUARANTINE" | "AMBIGUOUS_MATCH" | "SYNTAX_ERROR"
    reason: str
    warnings: List[str] = field(default_factory=list)


def check_dict_op_schema_coherence(source_code: str) -> List[str]:
    """
    AZ-03 + Sībawayh Cross-Function Schema Audit:
    Detects tagged-dictionary key mismatches across functions in the same module
    (for instance, `{"op": "pow", "base": u, "exp": n}` constructed in `parse_expr`/`diff_ast`
    while `eval_ast` branches on `op in {"add", ..., "pow"}` and indexes `node["left"]`).
    Returns a list of human-readable drift warnings (empty if coherent).
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    constructed_keys: Dict[str, Set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            str_keys: List[Optional[str]] = []
            tag_val: Optional[str] = None
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    str_keys.append(k.value)
                    if k.value in ("op", "type", "kind", "tag") and isinstance(v, ast.Constant) and isinstance(v.value, str):
                        tag_val = f"{k.value}={v.value}"
                else:
                    str_keys.append(None)
            if tag_val and all(sk is not None for sk in str_keys):
                constructed_keys.setdefault(tag_val, set()).update(sk for sk in str_keys if sk)

    if not constructed_keys:
        return []

    warnings: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            matched_tags: List[str] = []
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
                    comp = sub.comparators[0]
                    if isinstance(sub.ops[0], ast.Eq) and isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                        for tk in ("op", "type", "kind", "tag"):
                            if f"{tk}={comp.value}" in constructed_keys:
                                matched_tags.append(f"{tk}={comp.value}")
                    elif isinstance(sub.ops[0], ast.In) and isinstance(comp, (ast.Set, ast.List, ast.Tuple)):
                        for elt in comp.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                for tk in ("op", "type", "kind", "tag"):
                                    if f"{tk}={elt.value}" in constructed_keys:
                                        matched_tags.append(f"{tk}={elt.value}")
            if not matched_tags:
                continue
            # Inspect direct body statements (excluding nested `if`/`elif` blocks that narrow further)
            read_keys: Set[str] = set()
            for stmt in node.body:
                if isinstance(stmt, ast.If):
                    continue
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                        sk = sub.slice.value
                        if sk not in ("op", "type", "kind", "tag"):
                            read_keys.add(sk)
            for tg in matched_tags:
                known = constructed_keys[tg]
                missing = sorted(rk for rk in read_keys if rk not in known)
                if missing:
                    warnings.append(
                        f"SCHEMA DRIFT [AZ-03]: Branch matching `{tg}` reads key(s) {missing}, "
                        f"but `{tg}` dicts are constructed with keys {sorted(known)}."
                    )
    return warnings[:4]


class AzhariWitnessLedger:
    """Enforces AZ-01 Tawaqquf: never edit an unread file or uncorroborated code span."""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.read_ranges: Dict[str, List[Tuple[int, int]]] = {}
        self.witnessed_files: Set[str] = set()
        self.executed_commands: List[str] = []

    def _norm(self, rel_path: str) -> str:
        return rel_path.strip().lstrip("./").replace("\\", "/")

    def record_read(self, rel_path: str, start_line: int, end_line: int) -> None:
        rp = self._norm(rel_path)
        self.witnessed_files.add(rp)
        self.read_ranges.setdefault(rp, []).append((int(start_line), int(end_line)))

    def record_search_hit(self, rel_path: str) -> None:
        self.witnessed_files.add(self._norm(rel_path))

    def record_command(self, cmd: str) -> None:
        self.executed_commands.append(cmd)

    def has_read_file(self, rel_path: str) -> bool:
        return self._norm(rel_path) in self.read_ranges

    def _span_overlaps_witnessed(self, rel_path: str, start_line: int, end_line: int) -> bool:
        ranges = self.read_ranges.get(self._norm(rel_path), [])
        for a, b in ranges:
            if a <= end_line and start_line <= b:
                return True
        return False

    def _nearest_verbatim_hint(self, content: str, old_text: str) -> str:
        """Finds the closest matching lines in `content` when `old_text` has minor whitespace/context drift."""
        file_lines = content.splitlines()
        needle_lines = [ln.strip() for ln in old_text.splitlines() if ln.strip()]
        if not needle_lines or not file_lines:
            return ""
        first_anchor = needle_lines[0]
        best_ratio = 0.0
        best_idx = -1
        win = max(1, min(len(old_text.splitlines()), 12))
        for i, fl in enumerate(file_lines):
            r = difflib.SequenceMatcher(None, first_anchor, fl.strip()).ratio()
            if r > best_ratio:
                best_ratio = r
                best_idx = i
        if best_idx == -1 or best_ratio < 0.55:
            return ""
        s = max(0, best_idx - 1)
        e = min(len(file_lines), best_idx + win + 2)
        snippet = "\n".join(file_lines[s:e])
        return f"\nClosest verbatim lines in `{s+1}..{e}`:\n```python\n{snippet}\n```"

    def verify_edit_precondition(self, rel_path: str, old_text: str, new_text: str) -> WitnessCheckResult:
        """
        AZ-01 Quarantine Gate BEFORE modifying disk:
          1. Rejects path traversal outside repo_root.
          2. Rejects editing any file the agent has not directly read via `read_file`.
          3. Rejects ambiguous or non-matching `old_text` (must match exactly once!).
          4. Rejects edits outside any line range the agent actually inspected.
          5. Pre-validates resulting Python file with `ast.parse` (AZ-03 *Mushāfahah*) BEFORE committing!
        """
        rp = self._norm(rel_path)
        full = (self.repo_root / rp).resolve()
        try:
            full.relative_to(self.repo_root)
        except ValueError:
            return WitnessCheckResult(False, "TAWAQQUF_QUARANTINE", f"Path escapes repository root: {rel_path}")

        if not full.is_file():
            return WitnessCheckResult(
                False,
                "TAWAQQUF_QUARANTINE",
                f"TAWAQQUF [AZ-01]: File `{rp}` does not exist in repo. Call `search_repo` or `ast_lookup` first.",
            )

        if not self.has_read_file(rp):
            return WitnessCheckResult(
                False,
                "TAWAQQUF_QUARANTINE",
                f"TAWAQQUF [AZ-01]: You have NEVER called `read_file` on `{rp}`. Read the target lines before editing.",
            )

        content = full.read_text(encoding="utf-8", errors="replace")
        if not old_text:
            return WitnessCheckResult(False, "TAWAQQUF_QUARANTINE", "TAWAQQUF [AZ-01]: `old_text` cannot be empty.")

        count = content.count(old_text)
        if count == 0:
            hint = self._nearest_verbatim_hint(content, old_text)
            return WitnessCheckResult(
                False,
                "TAWAQQUF_QUARANTINE",
                f"TAWAQQUF [AZ-01]: `old_text` was not found verbatim in `{rp}`. Copy exact lines & indentation.{hint}",
            )
        if count > 1:
            return WitnessCheckResult(
                False,
                "AMBIGUOUS_MATCH",
                f"TAWAQQUF [AZ-01]: `old_text` matched {count} locations in `{rp}`. Include more surrounding context so it is unique.",
            )

        idx = content.index(old_text)
        start_line = content[:idx].count("\n") + 1
        end_line = start_line + old_text.count("\n")
        if not self._span_overlaps_witnessed(rp, start_line, end_line):
            return WitnessCheckResult(
                False,
                "TAWAQQUF_QUARANTINE",
                f"TAWAQQUF [AZ-01]: Target span `{rp}:L{start_line}-L{end_line}` was never inspected via `read_file`. Read those lines first.",
            )

        if old_text == new_text:
            return WitnessCheckResult(False, "TAWAQQUF_QUARANTINE", "No-op edit (`new_text == old_text`).")

        candidate = content.replace(old_text, new_text, 1)
        warnings: List[str] = []
        if rp.endswith(".py"):
            try:
                ast.parse(candidate, filename=rp)
            except SyntaxError as e:
                return WitnessCheckResult(
                    False,
                    "SYNTAX_ERROR",
                    f"MUSHAFAHAH [AZ-03]: Candidate edit introduces Python SyntaxError at {rp}:{e.lineno}: {e.msg}",
                )
            warnings.extend(check_dict_op_schema_coherence(candidate))

        warn_suffix = ("\n" + "\n".join(warnings)) if warnings else ""
        return WitnessCheckResult(
            True,
            "VERIFIED",
            f"Verified edit on {rp}:L{start_line}-L{end_line}{warn_suffix}",
            warnings=warnings,
        )
