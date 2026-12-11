#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
jawhari_ast_index.py
====================
Implements:
  - **JW-02** (Al-Jawharī, *al-Ṣiḥāḥ* L1154–1155): Reverse-Suffix (`Lām → Fāʾ`) Output-Contract Index
    — indexes a repository's classes, methods, and functions by BOTH symbol name (`Fāʾ`) AND output/return
    contract, raised exceptions, and base classes (`Lām`) so the agent locates real definitions in O(1).
  - **JW-03** (Al-Jawharī, *al-Ṣiḥāḥ* L1159–1163): Canonical Root-Key Hashing (`snake_case` / `camelCase` /
    underscore-stripped normalization) before lookup.
"""

from __future__ import annotations

import ast
import difflib
import math
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .spec_compiler import CompiledSpec


def canonical_root_key(name: str) -> str:
    """JW-03 canonical normalization: collapses case, underscores, and dunder wrappers."""
    s = name.strip().split(".")[-1]
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


@dataclass
class SymbolRecord:
    qualname: str
    name: str
    kind: str                # "class" | "function" | "method"
    rel_path: str
    lineno: int
    end_lineno: int
    signature: str
    return_type: str = ""
    raises: List[str] = field(default_factory=list)
    bases: List[str] = field(default_factory=list)
    doc_first_line: str = ""


def _unparse_safe(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    parts: List[str] = []
    all_pos = list(args.posonlyargs) + list(args.args)
    n_def = len(args.defaults)
    def_offset = len(all_pos) - n_def
    for idx, a in enumerate(all_pos):
        s = a.arg
        if a.annotation is not None:
            s += f": {_unparse_safe(a.annotation)}"
        if idx >= def_offset:
            s += f"={_unparse_safe(args.defaults[idx - def_offset])}"
        parts.append(s)
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for ka, kd in zip(args.kwonlyargs, args.kw_defaults):
        s = ka.arg
        if ka.annotation is not None:
            s += f": {_unparse_safe(ka.annotation)}"
        if kd is not None:
            s += f"={_unparse_safe(kd)}"
        parts.append(s)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    ret = f" -> {_unparse_safe(node.returns)}" if node.returns is not None else ""
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{node.name}({', '.join(parts)}){ret}"


def _collect_raised_exceptions(node: ast.AST) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Raise) and child.exc is not None:
            exc = child.exc
            name = ""
            if isinstance(exc, ast.Call):
                name = _unparse_safe(exc.func).split(".")[-1]
            elif isinstance(exc, ast.Name):
                name = exc.id
            elif isinstance(exc, ast.Attribute):
                name = exc.attr
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


class JawhariASTIndex:
    """Bidirectional (Fa' forward + Lam reverse-contract) repository AST index."""

    SKIP_DIRS = {
        ".git", "__pycache__", ".venv", "venv", "node_modules", "build", "dist",
        ".tox", ".eggs", "docs", "doc", "examples", "benchmarks",
    }

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.records: List[SymbolRecord] = []
        self.by_exact_name: Dict[str, List[SymbolRecord]] = defaultdict(list)
        self.by_qualname: Dict[str, List[SymbolRecord]] = defaultdict(list)
        self.by_root_key: Dict[str, List[SymbolRecord]] = defaultdict(list)
        # JW-02 Reverse-Suffix (Lām -> Fāʾ) indices:
        self.by_return_type: Dict[str, List[SymbolRecord]] = defaultdict(list)
        self.by_exception_raised: Dict[str, List[SymbolRecord]] = defaultdict(list)
        self.by_base_class: Dict[str, List[SymbolRecord]] = defaultdict(list)
        self.all_py_files: List[str] = []
        self._indexed_files: Set[str] = set()

    def scan_file_list(self) -> List[str]:
        """Fast O(files) scan of all repository .py files without parsing everything."""
        if self.all_py_files:
            return self.all_py_files
        found: List[str] = []
        for dirpath, dirnames, filenames in os.walk(self.repo_root):
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.endswith(".py"):
                    rel = os.path.relpath(os.path.join(dirpath, fn), self.repo_root).replace("\\", "/")
                    found.append(rel)
        found.sort()
        self.all_py_files = found
        return found

    def index_file(self, rel_path: str) -> None:
        if rel_path in self._indexed_files:
            return
        full = self.repo_root / rel_path
        if not full.is_file():
            return
        self._indexed_files.add(rel_path)
        try:
            src = full.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=rel_path)
        except SyntaxError:
            return

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases = [_unparse_safe(b).split(".")[-1] for b in node.bases]
                doc = (ast.get_docstring(node) or "").splitlines()[0][:120] if ast.get_docstring(node) else ""
                rec = SymbolRecord(
                    qualname=node.name,
                    name=node.name,
                    kind="class",
                    rel_path=rel_path,
                    lineno=node.lineno,
                    end_lineno=getattr(node, "end_lineno", node.lineno),
                    signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
                    bases=bases,
                    doc_first_line=doc,
                )
                self._add(rec)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_doc = (ast.get_docstring(item) or "").splitlines()[0][:120] if ast.get_docstring(item) else ""
                        m_ret = _unparse_safe(item.returns)
                        m_rec = SymbolRecord(
                            qualname=f"{node.name}.{item.name}",
                            name=item.name,
                            kind="method",
                            rel_path=rel_path,
                            lineno=item.lineno,
                            end_lineno=getattr(item, "end_lineno", item.lineno),
                            signature=_format_func_sig(item),
                            return_type=m_ret,
                            raises=_collect_raised_exceptions(item),
                            bases=bases,
                            doc_first_line=m_doc,
                        )
                        self._add(m_rec)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = (ast.get_docstring(node) or "").splitlines()[0][:120] if ast.get_docstring(node) else ""
                ret = _unparse_safe(node.returns)
                rec = SymbolRecord(
                    qualname=node.name,
                    name=node.name,
                    kind="function",
                    rel_path=rel_path,
                    lineno=node.lineno,
                    end_lineno=getattr(node, "end_lineno", node.lineno),
                    signature=_format_func_sig(node),
                    return_type=ret,
                    raises=_collect_raised_exceptions(node),
                    doc_first_line=doc,
                )
                self._add(rec)

    def _add(self, rec: SymbolRecord) -> None:
        self.records.append(rec)
        self.by_exact_name[rec.name].append(rec)
        self.by_qualname[rec.qualname].append(rec)
        self.by_root_key[canonical_root_key(rec.name)].append(rec)
        if rec.return_type:
            self.by_return_type[canonical_root_key(rec.return_type)].append(rec)
        for ex in rec.raises:
            self.by_exception_raised[ex].append(rec)
        for b in rec.bases:
            self.by_base_class[b].append(rec)

    def index_candidate_files(self, spec: CompiledSpec, max_files: int = 160) -> List[str]:
        """
        Smart O(1)-filtered AST indexing: scores repo source files against the compiled spec
        (excluding tests for localization priority) and AST-indexes the top candidate files.
        """
        all_files = self.scan_file_list()
        non_test = [f for f in all_files if not self._is_test_path(f)]
        if len(non_test) <= max_files:
            for f in non_test:
                self.index_file(f)
            return non_test

        # Score files by path token overlap with spec files, tracebacks, and symbols
        tokens: Set[str] = set()
        for f in spec.mentioned_files + [a[0] for a in spec.traceback_anchors]:
            for part in re.split(r"[/._-]+", f.lower()):
                if len(part) >= 3 and part != "py":
                    tokens.add(part)
        for s in spec.mentioned_symbols:
            for part in re.split(r"[._-]+", s.lower()):
                if len(part) >= 3:
                    tokens.add(part)
            rk = canonical_root_key(s)
            if len(rk) >= 4:
                tokens.add(rk)

        scored: List[Tuple[int, str]] = []
        exact_targets = set(spec.mentioned_files) | {a[0] for a in spec.traceback_anchors}
        for f in non_test:
            score = 0
            if f in exact_targets or any(f.endswith("/" + t) or t.endswith("/" + f) for t in exact_targets):
                score += 100
            fl = f.lower()
            for tok in tokens:
                if tok in fl:
                    score += 5
            if score > 0:
                scored.append((score, f))
        scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        chosen = [f for _, f in scored[:max_files]]
        for f in chosen:
            self.index_file(f)
        return chosen

    @staticmethod
    def _is_test_path(rel_path: str) -> bool:
        parts = rel_path.lower().split("/")
        return any(p in ("tests", "testing", "test") or p.startswith("test_") for p in parts)

    def lookup_symbol(self, query: str, limit: int = 8) -> List[SymbolRecord]:
        """Forward Fa' + JW-03 canonical root-key lookup."""
        q = query.strip().rstrip("()")
        hits = list(self.by_qualname.get(q, []))
        if not hits:
            leaf = q.split(".")[-1]
            hits = list(self.by_exact_name.get(leaf, []))
        if not hits:
            hits = list(self.by_root_key.get(canonical_root_key(q), []))
        # Prefer non-test source files first
        hits.sort(key=lambda r: (self._is_test_path(r.rel_path), len(r.rel_path), r.lineno))
        return hits[:limit]

    def lookup_by_output_contract(
        self,
        return_type: str = "",
        exception_name: str = "",
        base_class: str = "",
        limit: int = 10,
    ) -> List[SymbolRecord]:
        """JW-02 Reverse-Suffix (`Lam -> Fa'`) lookup by return contract, exception raised, or base class."""
        hits: List[SymbolRecord] = []
        if return_type:
            hits.extend(self.by_return_type.get(canonical_root_key(return_type), []))
        if exception_name:
            hits.extend(self.by_exception_raised.get(exception_name.strip(), []))
        if base_class:
            hits.extend(self.by_base_class.get(base_class.strip(), []))
        seen = set()
        deduped: List[SymbolRecord] = []
        for r in hits:
            key = (r.rel_path, r.lineno, r.qualname)
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        deduped.sort(key=lambda r: (self._is_test_path(r.rel_path), r.rel_path, r.lineno))
        return deduped[:limit]

    def _grep_files_literal(self, literal: str, subdir: str = ".") -> List[str]:
        """Fast repo-wide literal file search working identically in BOTH git repos and non-git directories."""
        if len(literal) < 3:
            return []
        has_git = (self.repo_root / ".git").exists()
        if has_git:
            pathspec = f"{subdir}/*.py" if subdir not in ("", ".") else "*.py"
            cmd = ["git", "grep", "-l", "-F", literal, "--", pathspec]
        else:
            cmd = ["grep", "-rlIF", "--include=*.py", "--exclude-dir=.git", "--exclude-dir=__pycache__", literal, subdir or "."]
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                timeout=8,
            )
            if cp.returncode != 0:
                return []
            return [ln.strip().lstrip("./") for ln in cp.stdout.splitlines() if ln.strip()]
        except Exception:
            return []

    def _git_grep_files(self, literal: str) -> List[str]:
        """Fast 30ms repo-wide literal search returning non-test .py files containing `literal`."""
        return [fp for fp in self._grep_files_literal(literal, ".") if not self._is_test_path(fp)]

    def _grep_definitions(self, sym: str) -> List[str]:
        """
        MB-03 + JW-02 Exact Definition-Site Grep (`class <sym>` / `def <sym>`):
        Finds the defining file in O(1) even when a symbol like `Rational`, `Min`, `Max`, or `floatformat`
        is referenced in >250 call sites across the repository!
        """
        leaf = sym.strip().rstrip("()").split(".")[-1]
        if len(leaf) < 3 or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", leaf):
            return []
        pat = rf"^[[:space:]]*(async[[:space:]]+def|def|class)[[:space:]]+{re.escape(leaf)}\b"
        has_git = (self.repo_root / ".git").exists()
        if has_git:
            cmd = ["git", "grep", "-l", "-E", pat, "--", "*.py"]
        else:
            cmd = ["grep", "-rlIE", "--include=*.py", "--exclude-dir=.git", "--exclude-dir=__pycache__", pat, "."]
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                timeout=8,
            )
            if cp.returncode != 0:
                return []
            return [
                ln.strip().lstrip("./")
                for ln in cp.stdout.splitlines()
                if ln.strip() and not self._is_test_path(ln.strip().lstrip("./"))
            ]
        except Exception:
            return []

    def _resolve_import_to_file(self, current_rel: str, module: Optional[str], level: int, imported_name: str = "") -> Optional[str]:
        """Resolves a Python `from ... import ...` statement to a repository `.py` file path if present."""
        all_set = set(self.all_py_files)
        cur_parts = Path(current_rel).parent.parts
        if level > 0:
            base_parts = list(cur_parts[: max(0, len(cur_parts) - (level - 1))])
            mod_parts = [p for p in (module or "").split(".") if p]
            cand_parts = base_parts + mod_parts
        else:
            cand_parts = [p for p in (module or "").split(".") if p]
        if not cand_parts:
            return None
        # Check `<mod>/<imported_name>.py`, `<mod>.py`, `<mod>/__init__.py`
        probes: List[str] = []
        if imported_name:
            probes.append("/".join(cand_parts + [imported_name]) + ".py")
        probes.append("/".join(cand_parts) + ".py")
        probes.append("/".join(cand_parts + ["__init__.py"]))
        for p in probes:
            if p in all_set and not self._is_test_path(p):
                return p
        return None

    def _expand_to_asl(
        self,
        seed_files: List[str],
        spec: CompiledSpec,
        file_scores: Dict[str, float],
        file_reasons: Dict[str, List[str]],
    ) -> None:
        """
        MB-03 (*al-Taṣghīr Yarudd ilā al-Aṣl*, al-Mubarrad *al-Muqtaḍab* L9863–9865):
        Strips wrapper/subclass layers from the top candidate files by traversing AST `ClassDef.bases`
        and package `ImportFrom` links (up to 2 hops) so parent base classes (e.g. `Basic -> Printable`
        in `_print_helpers.py`) and delegated core modules (`query.py -> sql/where.py`) surface into Top-8!
        """
        interest_keys: Set[str] = set()
        for s in spec.mentioned_symbols[:18]:
            interest_keys.add(s.split(".")[-1].lower())
            interest_keys.add(canonical_root_key(s))
        for kw in spec.prose_keywords[:16]:
            interest_keys.add(kw.lower())
            if kw.endswith("s") and len(kw) > 4:
                interest_keys.add(kw[:-1].lower())

        visited: Set[str] = set()
        frontier: List[Tuple[str, int]] = [(fp, 0) for fp in seed_files[:4]]
        while frontier:
            rp, hop = frontier.pop(0)
            if rp in visited or hop > 1:
                continue
            visited.add(rp)
            full = self.repo_root / rp
            if not full.is_file():
                continue
            try:
                tree = ast.parse(full.read_text(encoding="utf-8", errors="replace"), filename=rp)
            except SyntaxError:
                continue

            # Map imported symbol -> resolved file path
            sym_to_file: Dict[str, str] = {}
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        nm = alias.asname or alias.name
                        resolved = self._resolve_import_to_file(rp, node.module, node.level or 0, alias.name)
                        if resolved and resolved != rp:
                            sym_to_file[nm] = resolved
                            # If imported symbol or module stem overlaps issue interest keys, boost delegated module!
                            stem_l = Path(resolved).stem.lower().lstrip("_")
                            if (
                                alias.name.lower() in interest_keys
                                or canonical_root_key(alias.name) in interest_keys
                                or (len(stem_l) >= 4 and stem_l in interest_keys)
                            ):
                                boost = 18.0 if hop == 0 else 10.0
                                file_scores[resolved] += boost
                                file_reasons[resolved].append(f"MB03:import({alias.name}<-{Path(rp).name})")

            # Traverse AST class inheritance (`class Sub(Base)` -> file defining `Base`)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    cls_relevant = (
                        node.name.lower() in interest_keys
                        or canonical_root_key(node.name) in interest_keys
                        or hop >= 1
                        or (rp in seed_files[:2] and len(node.bases) > 0 and node.name.lower() == Path(rp).stem.lower())
                    )
                    if not cls_relevant:
                        continue
                    for b in node.bases:
                        b_name = _unparse_safe(b).split(".")[-1]
                        parent_fp = sym_to_file.get(b_name)
                        if parent_fp and parent_fp != rp:
                            boost = 22.0 if hop == 0 else 14.0
                            file_scores[parent_fp] += boost
                            file_reasons[parent_fp].append(f"MB03:base({node.name}->{b_name})")
                            if hop == 0 and parent_fp not in visited:
                                frontier.append((parent_fp, 1))

    def localize_for_spec(self, spec: CompiledSpec, top_k: int = 8) -> List[Tuple[str, int, str]]:
        """
        KhalilSWE v3.5 Multi-Signal Localization Engine:
          1. Exact traceback & mentioned file anchors
          2. Diagnostic error-message literal grep (`df <= 8` -> instant exact file!)
          3. MB-03 + JW-02 Exact definition-site grep (`class`/`def` even for high-frequency/3-char symbols!)
          4. IDF-weighted repo-wide literal symbol grep
          5. FM-05 Prose-keyword path-stem & sub-root IDF matching (cures zero-symbol prose tickets!)
          6. JW-02 AST symbol & exception-raised indexing
          7. MB-03 (*al-Taṣghīr Yarudd ilā al-Aṣl*) AST superclass & delegated-import expansion
        """
        self.scan_file_list()
        file_scores: Dict[str, float] = defaultdict(float)
        file_reasons: Dict[str, List[str]] = defaultdict(list)

        # 1. Exact traceback & mentioned file anchors
        for fp, ln in spec.traceback_anchors:
            matches = [f for f in self.all_py_files if f == fp or f.endswith("/" + fp)]
            for m in matches[:2]:
                if not self._is_test_path(m):
                    file_scores[m] += 80.0
                    file_reasons[m].append(f"traceback:{ln}")

        for fp in spec.mentioned_files:
            matches = [f for f in self.all_py_files if f == fp or f.endswith("/" + fp)]
            for m in matches[:2]:
                if not self._is_test_path(m):
                    file_scores[m] += 50.0
                    file_reasons[m].append("mentioned_file")

        # 2. Exact diagnostic error-message literal grep (e.g. "The Max/Min functions must have arguments.")
        for emsg in spec.error_messages[:4]:
            # Prefer a clean core slice free of variable interpolation quotes
            clean_frag = re.split(r"['\"%{}]", emsg)[0].strip()
            if len(clean_frag) < 14:
                clean_frag = emsg[:42].strip()
            if len(clean_frag) >= 14:
                ehits = self._git_grep_files(clean_frag[:48])
                if 1 <= len(ehits) <= 8:
                    boost = 55.0 / math.log2(2.0 + len(ehits))
                    for fp in ehits:
                        file_scores[fp] += boost
                        file_reasons[fp].append(f"errmsg(df={len(ehits)})")

        # 3. MB-03 + JW-02 Exact definition-site grep (`class`/`def`) for symbols (incl. 3-char & ubiquitous!)
        def_terms: List[str] = []
        seen_def: Set[str] = set()
        for sym in spec.mentioned_symbols[:20]:
            leaf = sym.split(".")[-1]
            if len(leaf) >= 3 and leaf not in seen_def:
                seen_def.add(leaf)
                def_terms.append(leaf)
        for kw in spec.prose_keywords[:16]:
            if len(kw) >= 5 and kw not in seen_def:
                seen_def.add(kw)
                def_terms.append(kw)

        grep_candidates: Set[str] = set()
        for term in def_terms[:24]:
            dhits = self._grep_definitions(term)
            if 1 <= len(dhits) <= 24:
                boost = 48.0 / math.log2(2.0 + len(dhits))
                for fp in dhits[:12]:
                    file_scores[fp] += boost
                    if len(file_reasons[fp]) < 6:
                        file_reasons[fp].append(f"def:{term}(df={len(dhits)})")
                    grep_candidates.add(fp)

        # 4. Fast IDF-weighted literal grep over extracted identifiers & leaf symbols (30ms/query!)
        grep_terms: List[str] = []
        seen_t: Set[str] = set()
        for sym in spec.mentioned_symbols[:24]:
            leaf = sym.split(".")[-1]
            for cand in (sym, leaf):
                if (len(cand) >= 4 or (len(cand) == 3 and cand[0].isupper())) and cand not in seen_t:
                    seen_t.add(cand)
                    grep_terms.append(cand)
        for exc in spec.mentioned_exceptions[:4]:
            if exc not in seen_t:
                seen_t.add(exc)
                grep_terms.append(exc)
        # Also include distinctive prose keywords when symbol list is sparse!
        if len(grep_terms) < 6:
            for kw in spec.prose_keywords[:8]:
                if len(kw) >= 5 and kw not in seen_t:
                    seen_t.add(kw)
                    grep_terms.append(kw)

        for term in grep_terms[:18]:
            hits = self._git_grep_files(term)
            df = len(hits)
            if df == 0 or df > 250:
                continue
            idf = 34.0 / math.log2(2.0 + df)
            for fp in hits[:80]:
                file_scores[fp] += idf
                if len(file_reasons[fp]) < 6:
                    file_reasons[fp].append(f"grep:{term}(df={df})")
                grep_candidates.add(fp)

        # 5. FM-05 Prose-Keyword Path-Stem & Sub-Root Matching (O(files), zero subprocesses!)
        non_test_files = [f for f in self.all_py_files if not self._is_test_path(f)]
        stem_tokens: List[str] = []
        seen_st: Set[str] = set()
        for kw in spec.prose_keywords[:16]:
            cands = [kw]
            if kw.endswith("s") and len(kw) >= 5:
                cands.append(kw[:-1])
            for c in cands:
                if len(c) >= 4 and c not in seen_st:
                    seen_st.add(c)
                    stem_tokens.append(c)
        for st in stem_tokens:
            exact_stem_hits = [f for f in non_test_files if Path(f).stem.lower() == st]
            if 1 <= len(exact_stem_hits) <= 12:
                boost = 38.0 / math.log2(2.0 + len(exact_stem_hits))
                for fp in exact_stem_hits:
                    file_scores[fp] += boost
                    file_reasons[fp].append(f"FM05:stem={st}")
            path_hits = [f for f in non_test_files if st in f.lower()]
            if 1 <= len(path_hits) <= 45:
                boost = 14.0 / math.log2(2.0 + len(path_hits))
                for fp in path_hits[:25]:
                    file_scores[fp] += boost
                    if len(file_reasons[fp]) < 6:
                        file_reasons[fp].append(f"FM05:path={st}")

        # 6. Index top filename + grep candidates with JW-02 AST for exact `def`/`class`/`raises` boost!
        self.index_candidate_files(spec, max_files=80)
        for fp, _ in sorted(((f, file_scores[f]) for f in grep_candidates), key=lambda x: -x[1])[:80]:
            self.index_file(fp)

        for sym in spec.mentioned_symbols[:18]:
            for rec in self.lookup_symbol(sym, limit=4):
                if not self._is_test_path(rec.rel_path):
                    file_scores[rec.rel_path] += 22.0 if rec.qualname == sym else 12.0
                    file_reasons[rec.rel_path].append(f"def {rec.qualname}@{rec.lineno}")

        for exc in spec.mentioned_exceptions[:6]:
            for rec in self.lookup_by_output_contract(exception_name=exc, limit=5):
                if not self._is_test_path(rec.rel_path):
                    file_scores[rec.rel_path] += 8.0
                    file_reasons[rec.rel_path].append(f"raises {exc}@{rec.lineno}")

        # 7. MB-03 (*al-Taṣghīr Yarudd ilā al-Aṣl*): Expand top leads to parent base classes & delegated imports
        prelim_top = [f for f, _ in sorted(file_scores.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:4]]
        if prelim_top:
            self._expand_to_asl(prelim_top, spec, file_scores, file_reasons)

        ranked = sorted(file_scores.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:top_k]
        return [(f, int(round(sc)), ", ".join(dict.fromkeys(file_reasons[f]))[:160]) for f, sc in ranked]

    def file_outline(self, rel_path: str) -> str:
        """Compact AST skeleton of a file (classes, signatures, line ranges)."""
        self.index_file(rel_path)
        recs = [r for r in self.records if r.rel_path == rel_path]
        recs.sort(key=lambda r: r.lineno)
        if not recs:
            return f"(no AST symbols parsed in {rel_path})"
        lines = [f"[JW-02 AST Outline: {rel_path}]"]
        for r in recs[:120]:
            indent = "  " if r.kind == "method" else ""
            ex = f" | raises={','.join(r.raises[:3])}" if r.raises else ""
            lines.append(f"{indent}L{r.lineno}-L{r.end_lineno}: {r.signature}{ex}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # KhalilSWE v3: Symbol-Level Reader, Caller Finder, Test Mapper, Turn-0 Preload
    # -----------------------------------------------------------------------
    def find_symbol_in_file(self, rel_path: str, symbol: str) -> Optional[SymbolRecord]:
        """Resolves `Class.method`, `method`, or `Class` in `rel_path` via exact or JW-03 root-key match."""
        rp = rel_path.strip().lstrip("./").replace("\\", "/")
        q = symbol.strip().rstrip("()")
        if not rp or not q:
            return None
        self.index_file(rp)
        recs = [r for r in self.records if r.rel_path == rp]
        if not recs:
            return None
        # 1. Exact qualname match
        for r in recs:
            if r.qualname == q:
                return r
        # 2. Case-insensitive qualname match
        ql = q.lower()
        for r in recs:
            if r.qualname.lower() == ql:
                return r
        # 3. Exact leaf name match (prefer methods/functions if `.` wasn't specified, else exact)
        leaf = q.split(".")[-1]
        leaf_hits = [r for r in recs if r.name == leaf]
        if leaf_hits:
            return leaf_hits[0]
        # 4. JW-03 canonical root-key match
        rk = canonical_root_key(q)
        for r in recs:
            if canonical_root_key(r.name) == rk or canonical_root_key(r.qualname) == rk:
                return r
        return None

    def suggest_symbols_in_file(self, rel_path: str, symbol: str, limit: int = 8) -> List[SymbolRecord]:
        """Returns closest AST symbols in `rel_path` when `symbol` has a typo or partial name."""
        rp = rel_path.strip().lstrip("./").replace("\\", "/")
        self.index_file(rp)
        recs = [r for r in self.records if r.rel_path == rp]
        if not recs:
            return []
        q = symbol.strip().lower()
        scored: List[Tuple[float, SymbolRecord]] = []
        for r in recs:
            sub_bonus = 0.35 if (q and (q in r.qualname.lower() or r.name.lower() in q)) else 0.0
            ratio = max(
                difflib.SequenceMatcher(None, q, r.qualname.lower()).ratio(),
                difflib.SequenceMatcher(None, q.split(".")[-1], r.name.lower()).ratio(),
            )
            scored.append((ratio + sub_bonus, r))
        scored.sort(key=lambda x: (-x[0], x[1].lineno))
        return [r for _, r in scored[:limit]]

    def find_callers(
        self,
        symbol: str,
        exclude_file: str = "",
        limit: int = 16,
        strict_exclude: bool = False,
    ) -> List[Tuple[str, int, str]]:
        """
        Fast git-grep caller lookup across the repository (non-test callers first, plus up to 4 test usages).
        Excludes `def <symbol>` / `class <symbol>` definition headers.
        When `strict_exclude=True`, `exclude_file` is always omitted from results.
        """
        leaf = symbol.strip().rstrip("()").split(".")[-1]
        if len(leaf) < 2:
            return []
        pat = rf"(\.|^|[^A-Za-z0-9_]){re.escape(leaf)}\s*\("
        cmd = (
            ["git", "grep", "-n", "-I", "-E", pat]
            if (self.repo_root / ".git").exists()
            else ["grep", "-rnIE", "--exclude-dir=.git", "--exclude-dir=__pycache__", pat, "."]
        )
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                timeout=12,
            )
        except Exception:
            return []
        if cp.returncode != 0:
            return []

        def_re = re.compile(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(leaf)}\b")
        src_hits: List[Tuple[str, int, str]] = []
        test_hits: List[Tuple[str, int, str]] = []
        ex_norm = exclude_file.strip().lstrip("./").replace("\\", "/")

        for raw in cp.stdout.splitlines():
            parts = raw.split(":", 2)
            if len(parts) < 3:
                continue
            fp, ln_s, code = parts[0].lstrip("./").replace("\\", "/"), parts[1], parts[2].strip()
            if not ln_s.isdigit():
                continue
            if def_re.match(code):
                continue
            if ex_norm and fp == ex_norm and (strict_exclude or len(src_hits) >= 4):
                continue
            item = (fp, int(ln_s), code[:140])
            if self._is_test_path(fp):
                if len(test_hits) < 4:
                    test_hits.append(item)
            else:
                src_hits.append(item)
                if len(src_hits) >= limit:
                    break

        return (src_hits[: max(1, limit - min(4, len(test_hits)))] + test_hits)[:limit]

    def _django_test_label(self, test_rel_path: str) -> Optional[str]:
        rp = test_rel_path.replace("\\", "/")
        if not rp.startswith("tests/") or not rp.endswith(".py"):
            return None
        inner = rp[len("tests/") : -3]
        parts = [p for p in inner.split("/") if p]
        if not parts:
            return None
        if parts[-1] == "__init__":
            parts = parts[:-1]
        elif parts[-1] == "tests" and len(parts) >= 2:
            parts = parts[:-1]
        return ".".join(parts) if parts else None

    def find_related_tests(
        self,
        source_files: List[str],
        spec: CompiledSpec,
        top_k: int = 5,
    ) -> List[Tuple[str, str]]:
        """
        Maps localized source files + issue symbols to companion test files and concrete runnable commands!
        Works for Django (`tests/runtests.py <label>`), SymPy (`pytest`), generic Python (`pytest`),
        and JS/TS (`npm test` / `npx jest` / `npx vitest`).
        """
        self.scan_file_list()
        is_django = (self.repo_root / "tests" / "runtests.py").is_file() and (self.repo_root / "django").is_dir()
        test_files = [
            f for f in self.all_py_files
            if self._is_test_path(f)
            and not f.endswith("__init__.py")
            and not re.match(r"^\d{4}_", Path(f).name)
            and "/migrations/" not in f
            and "_migrations/" not in f
            and (Path(f).name.startswith("test") or Path(f).name.endswith("_tests.py"))
        ]
        test_file_set = set(test_files)
        scores: Dict[str, float] = defaultdict(float)

        # 1. Stem & subpackage alignment with top source leads
        stems: Set[str] = set()
        dirs: Set[str] = set()
        for sf in source_files[:5]:
            p = Path(sf)
            if p.stem and p.stem not in ("__init__", "base", "utils", "models", "views"):
                stems.add(p.stem.lower())
            for part in p.parts[:-1]:
                if len(part) >= 3 and part.lower() not in ("django", "sympy", "src", "lib", "core", "contrib"):
                    dirs.add(part.lower())

        for tf in test_files:
            tl = tf.lower()
            t_stem = Path(tf).stem.lower()
            for st in stems:
                if t_stem == f"test_{st}" or t_stem == f"{st}_tests" or st in t_stem:
                    scores[tf] += 28.0
                elif f"/{st}/" in f"/{tl}":
                    scores[tf] += 18.0
            for d in dirs:
                if f"/{d}/" in f"/{tl}" or f"/{d}_" in f"/{tl}":
                    scores[tf] += 10.0

        # 2. Fast literal grep inside test files for top mentioned symbols (strictly restricted to `test_file_set`!)
        test_subdir = "tests" if (self.repo_root / "tests").is_dir() else "."
        for sym in spec.mentioned_symbols[:10]:
            leaf = sym.split(".")[-1]
            if len(leaf) < 4:
                continue
            raw_hits = self._grep_files_literal(leaf, test_subdir)
            hits = [h for h in raw_hits if h in test_file_set]
            if 0 < len(hits) <= 100:
                idf = 28.0 / math.log2(2.0 + len(hits))
                for h in hits[:35]:
                    scores[h] += idf

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:top_k]
        out: List[Tuple[str, str]] = []
        for tf, _ in ranked:
            if is_django:
                lbl = self._django_test_label(tf)
                cmd = f"python3 tests/runtests.py {lbl} --parallel=1 -v 2" if lbl else f"python3 tests/runtests.py --parallel=1"
            else:
                cmd = f"python3 -m pytest -q {tf}"
            out.append((tf, cmd))
        return out

    def preload_target_symbol_spans(
        self,
        leads: List[Tuple[str, int, str]],
        spec: CompiledSpec,
        max_snippets: int = 2,
        max_lines_per_snippet: int = 70,
    ) -> List[Tuple[str, int, int, str, str]]:
        """
        Turn-0 zero-leakage auto-witness preloader: inspects the top localized source files from the clean
        base commit and extracts up to `max_snippets` exact target symbol bodies or traceback anchors so
        the agent does NOT waste Turns 1-3 paginating `read_file`!
        """
        preloaded: List[Tuple[str, int, int, str, str]] = []
        seen_spans: Set[Tuple[str, int]] = set()

        # Priority 1: Exact traceback line anchors in non-test repo files
        for tb_fp, tb_ln in spec.traceback_anchors[:2]:
            matches = [f for f in self.all_py_files if (f == tb_fp or f.endswith("/" + tb_fp)) and not self._is_test_path(f)]
            if not matches:
                continue
            rp = matches[0]
            full = self.repo_root / rp
            if not full.is_file():
                continue
            lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
            s_ln = max(1, tb_ln - 15)
            e_ln = min(len(lines), s_ln + max_lines_per_snippet - 1)
            if (rp, s_ln) not in seen_spans and s_ln <= e_ln:
                seen_spans.add((rp, s_ln))
                preloaded.append((rp, s_ln, e_ln, f"traceback@{tb_ln}", "\n".join(lines[s_ln - 1 : e_ln])))
                if len(preloaded) >= max_snippets:
                    return preloaded

        # Priority 2: Explicitly mentioned symbols found via AST inside top 5 distinct localized files (1 per file)
        seen_files: Set[str] = {p[0] for p in preloaded}
        lead_files = [fp for fp, _, _ in leads[:5]]
        for rp in lead_files:
            if rp in seen_files:
                continue
            self.index_file(rp)
            full = self.repo_root / rp
            if not full.is_file():
                continue
            lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
            # Prefer exact dotted/method/function symbols over broad class headers!
            ranked_syms = sorted(
                spec.mentioned_symbols[:12],
                key=lambda s: (0 if "." in s else 1, 0 if s and s[0].islower() else 1),
            )
            matched_recs = [
                r for s in ranked_syms
                if (r := self.find_symbol_in_file(rp, s)) is not None
            ]
            matched_recs.sort(key=lambda r: (0 if r.kind in ("method", "function") else 1, r.lineno))
            for rec in matched_recs:
                if rec.kind == "class" and (rec.end_lineno - rec.lineno) > max_lines_per_snippet:
                    # For large classes, show class header + __init__ window rather than truncating randomly
                    s_ln = rec.lineno
                    e_ln = min(rec.end_lineno, s_ln + min(45, max_lines_per_snippet) - 1)
                else:
                    s_ln = rec.lineno
                    e_ln = min(rec.end_lineno, s_ln + max_lines_per_snippet - 1)
                if (rp, s_ln) not in seen_spans and s_ln <= e_ln:
                    seen_spans.add((rp, s_ln))
                    seen_files.add(rp)
                    preloaded.append((rp, s_ln, e_ln, f"symbol:{rec.qualname}", "\n".join(lines[s_ln - 1 : e_ln])))
                    if len(preloaded) >= max_snippets:
                        return preloaded
                    break
        return preloaded
