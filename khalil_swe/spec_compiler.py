#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
spec_compiler.py
================
Implements:
  - **AK-02** (Al-Akhfash, *Maʿānī al-Qurʾān* L438–443): De Morgan Negation-Disjunction Compiler
    (`"must not X or Y"` -> `NOT(X) AND NOT(Y)`, preventing notorious LLM assertion/logic inversion).
  - **FS-01** (Ibn Fāris, *al-Ṣāḥibī* L2528–2538): Speech-Act & Modal (`WĀJIB / JĀʾIZ / MUMTANIʿ`) Triage.
  - **FS-03** (Ibn Fāris, *al-Ṣāḥibī* L205–207): *Bāb al-Taghlīb* Dominance-Lattice Risk Promotion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class CompiledConstraint:
    raw: str
    polarity: str          # "POSITIVE_WAJIB" | "NEGATIVE_MUMTANI" | "DEMORGAN_CONJUNCTION"
    formal_logic: str
    clauses: List[str] = field(default_factory=list)


@dataclass
class CompiledSpec:
    speech_act: str                     # "BUG_FIX" | "FEATURE_ADD" | "REFACTOR" | "REGRESSION_FIX"
    complexity_tier: str                # "SINGLE_UNIT" | "MULTI_FILE_HIGH_RISK" (via FS-03 Taghlib)
    mentioned_files: List[str]
    mentioned_symbols: List[str]
    mentioned_exceptions: List[str]
    traceback_anchors: List[Tuple[str, int]]
    positive_constraints: List[CompiledConstraint]
    negated_constraints: List[CompiledConstraint]
    demorgan_warnings: List[CompiledConstraint]
    error_messages: List[str] = field(default_factory=list)
    prose_keywords: List[str] = field(default_factory=list)

    def to_compact_brief(self) -> str:
        lines = [
            f"[KhalilSWE Spec Compiler | AK-02 + FS-01 + FS-03]",
            f"Act: {self.speech_act} | Risk Tier (Taghlib): {self.complexity_tier}",
        ]
        if self.mentioned_files:
            lines.append("Mentioned files: " + ", ".join(self.mentioned_files[:10]))
        if self.traceback_anchors:
            lines.append(
                "Traceback anchors: "
                + ", ".join(f"{f}:{ln}" for f, ln in self.traceback_anchors[:8])
            )
        if self.mentioned_symbols:
            lines.append("Key symbols: " + ", ".join(self.mentioned_symbols[:14]))
        if self.mentioned_exceptions:
            lines.append("Exceptions raised/cited: " + ", ".join(self.mentioned_exceptions[:8]))
        if self.demorgan_warnings:
            lines.append("CRITICAL De Morgan Negated Constraints [AK-02] (BOTH clauses forbidden!):")
            for c in self.demorgan_warnings[:4]:
                lines.append(f"  - {c.formal_logic}  (from: {c.raw[:140]})")
        if self.negated_constraints:
            lines.append("Prohibitions [MUMTANI']:")
            for c in self.negated_constraints[:4]:
                lines.append(f"  - {c.raw[:150]}")
        if self.positive_constraints:
            lines.append("Required behaviors [WAJIB]:")
            for c in self.positive_constraints[:4]:
                lines.append(f"  - {c.raw[:150]}")
        return "\n".join(lines)


_FILE_RE = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_./-]+\.py)\b")
_TB_RE = re.compile(r'File\s+"([^"]+\.py)",\s+line\s+(\d+)')
_EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")
_BACKTICK_SYM_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*(?:\(\))?)`")
_DOTTED_SYM_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_.]*)\b")
_DEF_CLASS_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_ALLCAPS_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\b")
_CAMEL_RE = re.compile(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9_]*)\b")
_SNAKE_RE = re.compile(r"\b([a-z][a-z0-9]*_[a-z0-9_]{2,})\b")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\(")
_CAP_IDENT_RE = re.compile(r"\b([A-Z][a-z]{2,22})\b")
_PROSE_WORD_RE = re.compile(r"\b([a-z][a-z0-9_]{3,28})\b")
_ERR_MSG_RE = re.compile(
    r"(?:Error|Exception|Warning)\s*:\s*([^\n`\"']{14,90})|[\"']([A-Za-z][A-Za-z0-9_ ,./():%-]{15,80})[\"']"
)

_STOP_SYMS = {
    "self", "cls", "none", "true", "false", "print", "str", "int", "float", "list", "dict", "set", "tuple",
    "object", "models", "model", "django", "sympy", "pytest", "python", "version", "description", "traceback",
    "expected", "actual", "example", "return", "import", "from", "super", "type", "isinstance", "getattr",
    "setattr", "hasattr", "range", "enumerate", "format", "assert", "raise", "test", "tests",
}

_STOP_CAP_PROSE = {
    "the", "when", "after", "given", "hello", "note", "this", "that", "these", "those", "with", "from",
    "for", "but", "and", "now", "right", "new", "using", "following", "however", "instead", "also", "see",
    "here", "there", "some", "all", "any", "other", "most", "only", "while", "since", "before", "during",
    "class", "filter", "description", "expected", "actual", "example", "current", "provide", "allow", "make",
    "making", "please", "thanks", "issue", "bug", "error", "fix", "update", "remove", "change", "move",
    "running", "failed", "fails", "works", "working", "broken", "invalid", "empty", "default", "value",
    "values", "type", "types", "name", "names", "file", "files", "line", "lines", "code", "method",
    "methods", "function", "functions", "object", "objects", "case", "cases", "result", "results", "output",
    "input", "calling", "called", "returns", "raises", "raised", "should", "would", "could", "cannot",
    "does", "doesn", "don", "used", "using", "work", "workaround", "commit", "version", "master", "branch",
    "django", "sympy", "python", "sqlite", "postgres", "postgresql", "mysql", "oracle", "linux", "windows",
    "http", "html", "json", "yaml", "toml", "true", "false", "none", "self", "string", "integer", "boolean",
    "model", "models", "admin", "form", "forms", "field", "fields", "query", "queries", "migration",
    "migrations", "database", "databases", "table", "tables", "template", "templates", "view", "views",
    "request", "requests", "response", "responses", "user", "users", "data", "status", "defined", "defining",
    "unexpected", "simple", "particular", "weird", "behavior", "behaviour", "similarly", "previously",
    "currently", "recently", "probably", "actually", "basically", "generally", "normally", "usually",
    "first", "second", "third", "last", "modified", "people", "someone", "everyone", "something", "anything",
    "nothing", "everything", "another", "either", "neither", "whether", "because", "although", "though",
    "without", "within", "between", "through", "against", "about", "above", "below", "under", "over",
    "into", "onto", "upon", "like", "just", "even", "still", "already", "always", "never", "often", "very",
    "much", "many", "more", "less", "same", "different", "other", "such", "both", "each", "every", "well",
    "good", "better", "best", "wrong", "incorrect", "correct", "proper", "properly", "possible", "necessary",
    "impossible", "unable", "sure", "pretty", "quite", "rather", "looks", "seems", "think", "believe",
    "found", "discovered", "noticed", "tried", "trying", "want", "wanted", "need", "needed", "needs",
    "create", "created", "creating", "generated", "generating", "provided", "providing", "passed", "passing",
    "returned", "returning", "added", "adding", "changed", "changing", "dropped", "dropping", "missing",
    "extra", "additional", "custom", "standard", "native", "natively", "fallback", "support", "supported",
    "lacking", "compliance", "section", "strip", "stripping", "removed", "violates", "coding", "style",
    "sorted", "independent", "order", "ordering", "combine", "combined", "fast", "slow", "performance",
    "time", "spent", "long", "short", "large", "small", "zero", "argument", "arguments", "parameter",
    "parameters", "option", "options", "check", "script", "inconsistent", "uses", "intending", "both",
    "drops", "precision", "numbers", "number", "numeric", "mathematical", "operator", "operators",
    "expressions", "expression", "complicated", "constant", "turns", "prints", "behaves", "weirdly",
    "wierdly", "immediate", "cause", "related", "duplicate", "guess", "complex", "poly",
}

_STOP_PROSE_KW = _STOP_CAP_PROSE | {
    "have", "that", "with", "this", "from", "they", "will", "would", "there", "their", "what", "about",
    "which", "when", "make", "like", "just", "know", "take", "into", "year", "your", "some", "them",
    "than", "then", "look", "only", "come", "over", "think", "also", "back", "after", "work", "first",
    "well", "even", "want", "give", "most", "been", "were", "being", "does", "done", "doing", "made",
    "using", "used", "uses", "test", "tests", "testing", "pytest", "assert", "print", "return", "import",
    "class", "self", "true", "false", "none", "pass", "fail", "fails", "failed", "failing", "error",
    "errors", "exception", "traceback", "line", "file", "code", "issue", "ticket", "problem", "solution",
    "example", "expected", "actual", "output", "input", "result", "results", "value", "values", "name",
    "names", "type", "types", "list", "dict", "tuple", "bool", "float", "bytes", "char", "text", "item",
    "items", "object", "objects", "instance", "instances", "attribute", "attributes", "argument", "arguments",
    "param", "params", "parameter", "parameters", "kwarg", "kwargs", "args", "call", "calls", "called",
    "calling", "method", "methods", "function", "functions", "module", "modules", "package", "packages",
    "library", "version", "versions", "django", "sympy", "python", "github", "https", "http", "stackoverflow",
    "questions", "blob", "blame", "main", "master", "pull", "files", "diff", "commit", "fixing", "fixed",
    "fixes", "triggered", "regression", "upgrade", "upgrading", "since", "below", "above", "instead",
    "however", "therefore", "otherwise", "currently", "previously", "actually", "probably", "certain",
    "following", "given", "show", "shows", "shown", "seems", "seem", "look", "looks", "looking", "find",
    "found", "keep", "kept", "start", "stop", "help", "please", "thank", "thanks", "hello", "sorry",
}

# AK-02: Negation governing disjunction ("must not A or B", "doesn't X or Y", "neither X nor Y", "never A or B")
_DEMORGAN_RE = re.compile(
    r"\b(?:must\s+not|should\s+not|shouldn't|cannot|can't|do\s+not|don't|does\s+not|doesn't|never|not|neither)\s+"
    r"([^.,;\n]{3,90}?)\s+(?:or|nor)\s+([^.,;\n]{3,90})",
    re.IGNORECASE,
)
_NEG_SENT_RE = re.compile(
    r"\b(?:must\s+not|should\s+not|shouldn't|never|cannot|can't|fails?\s+to|doesn't|does\s+not|broken|instead\s+of)\b",
    re.IGNORECASE,
)
_POS_SENT_RE = re.compile(
    r"\b(?:should|must|expected\s+to|needs?\s+to|ought\s+to|returns?|raises?)\b",
    re.IGNORECASE,
)


def _dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _normalize_repo_path(p: str) -> str:
    p = p.strip().lstrip("./").replace("\\", "/")
    # Strip virtualenv/site-packages prefixes AND duplicate repo/repo/ roots via rfind (KhalilSWE v3.5)
    if "site-packages/" in p:
        p = p[p.rfind("site-packages/") + len("site-packages/") :]
    for marker in ("/django/", "/sympy/", "/_pytest/", "/flask/", "/requests/", "/sklearn/", "/matplotlib/"):
        if marker in p:
            p = p[p.rfind(marker) + 1 :]
    for prefix in ("django/", "sympy/", "flask/", "requests/"):
        while p.startswith(prefix + prefix):
            p = p[len(prefix) :]
    return p


def compile_issue_spec(problem_statement: str) -> CompiledSpec:
    """Deterministically compiles a natural-language GitHub issue via AK-02 + FS-01 + FS-03."""
    # Strip hidden HTML comments before symbol/constraint extraction so covert comment payloads cannot poison localization.
    text = re.sub(r"<!--[\s\S]{0,4000}?-->", " ", problem_statement or "")
    low = text.lower()

    # 1. FS-01 Speech-Act Classification
    if any(k in low for k in ("regression", "used to work", "worked in", "broke in", "since commit")):
        speech_act = "REGRESSION_FIX"
    elif any(k in low for k in ("traceback", "error", "exception", "crash", "bug", "fails", "broken", "wrong", "incorrect")):
        speech_act = "BUG_FIX"
    elif any(k in low for k in ("refactor", "clean up", "deprecate")):
        speech_act = "REFACTOR"
    else:
        speech_act = "FEATURE_ADD"

    # 2. Extract file paths, traceback anchors, exceptions, symbols
    raw_files = [_normalize_repo_path(m.group(1)) for m in _FILE_RE.finditer(text)]
    mentioned_files = _dedup_keep_order([f for f in raw_files if not f.startswith("test_") or "/" in f])

    tb_anchors: List[Tuple[str, int]] = []
    seen_tb = set()
    for m in _TB_RE.finditer(text):
        fp = _normalize_repo_path(m.group(1))
        ln = int(m.group(2))
        if (fp, ln) not in seen_tb:
            seen_tb.add((fp, ln))
            tb_anchors.append((fp, ln))

    mentioned_exceptions = _dedup_keep_order([m.group(1) for m in _EXC_RE.finditer(text)])

    syms: List[str] = []
    for m in _BACKTICK_SYM_RE.finditer(text):
        s = m.group(1).rstrip("()")
        if len(s) >= 2 and not s.endswith(".py") and s.lower() not in _STOP_SYMS:
            syms.append(s)
    for m in _ALLCAPS_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS and s.lower() not in _STOP_CAP_PROSE and ("_" in s or s in ("XOR", "MOD", "HEAD", "GET", "POST", "SQL", "ORM", "M2M", "MTI", "DMP")):
            syms.append(s)
    for m in _CAMEL_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS and not s.endswith(("Error", "Exception", "Warning")):
            syms.append(s)
    for m in _SNAKE_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS and not s.startswith(("test_", "__")):
            syms.append(s)
    for m in _DEF_CLASS_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS:
            syms.append(s)
    for m in _DOTTED_SYM_RE.finditer(text):
        s = m.group(1)
        if not s.endswith(".py") and not s[0].isdigit() and len(s) <= 80:
            if not any(s.lower().endswith(ext) for ext in (".com", ".org", ".io", ".txt", ".json", ".html", ".md")):
                syms.append(s)
    for m in _CALL_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS:
            syms.append(s)
    for m in _CAP_IDENT_RE.finditer(text):
        s = m.group(1)
        if s.lower() not in _STOP_SYMS and s.lower() not in _STOP_CAP_PROSE and not s.endswith(("Error", "Exception", "Warning")):
            syms.append(s)
    mentioned_symbols = _dedup_keep_order(syms)

    # Extract diagnostic error-message literals (for df=1 literal grep in KhalilSWE v3.5)
    err_msgs: List[str] = []
    for m in _ERR_MSG_RE.finditer(text):
        frag = (m.group(1) or m.group(2) or "").strip()
        # Strip dynamic placeholders or trailing paths
        if len(frag) >= 15 and not frag.startswith(("http", "/", "SELECT ", "INSERT ", "DELETE ")):
            err_msgs.append(frag[:80])
    error_messages = _dedup_keep_order(err_msgs)[:8]

    # Extract distinctive lowercase technical prose keywords (FM-05 stem/sub-root matching)
    kw_counts: Dict[str, int] = {}
    kw_order: List[str] = []
    for m in _PROSE_WORD_RE.finditer(low):
        w = m.group(1)
        if w in _STOP_PROSE_KW or w.isdigit() or w.startswith("test_"):
            continue
        if w not in kw_counts:
            kw_order.append(w)
            kw_counts[w] = 0
        kw_counts[w] += 1
    # Boost title/first-line technical words first, then high-frequency distinctive words
    first_line_low = text.splitlines()[0].lower() if text.splitlines() else ""
    kw_order.sort(key=lambda w: (0 if w in first_line_low else 1, -min(kw_counts[w], 4), -len(w)))
    prose_keywords = kw_order[:24]

    # 3. AK-02 De Morgan Compilation & Positive/Negative Constraint Extraction
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if 12 <= len(s.strip()) <= 320]
    demorgan_warnings: List[CompiledConstraint] = []
    negated: List[CompiledConstraint] = []
    positive: List[CompiledConstraint] = []

    seen_dm = set()
    for sent in sentences:
        if sent.startswith((">>>", "...", "File ", "Traceback")):
            continue
        m_dm = _DEMORGAN_RE.search(sent)
        if m_dm:
            c1 = m_dm.group(1).strip()
            c2 = m_dm.group(2).strip()
            key = (c1.lower()[:40], c2.lower()[:40])
            if key not in seen_dm:
                seen_dm.add(key)
                demorgan_warnings.append(
                    CompiledConstraint(
                        raw=sent,
                        polarity="DEMORGAN_CONJUNCTION",
                        formal_logic=f"NOT({c1}) AND NOT({c2})",
                        clauses=[c1, c2],
                    )
                )
        elif _NEG_SENT_RE.search(sent):
            negated.append(
                CompiledConstraint(
                    raw=sent,
                    polarity="NEGATIVE_MUMTANI",
                    formal_logic=f"FORBID: {sent}",
                    clauses=[sent],
                )
            )
        elif _POS_SENT_RE.search(sent):
            positive.append(
                CompiledConstraint(
                    raw=sent,
                    polarity="POSITIVE_WAJIB",
                    formal_logic=f"REQUIRE: {sent}",
                    clauses=[sent],
                )
            )

    # 4. FS-03 Taghlib Dominance Risk Promotion
    high_risk_signals = (
        len(mentioned_files) >= 2
        or len(tb_anchors) >= 2
        or len(demorgan_warnings) >= 1
        or any(k in low for k in ("migration", "security", "concurrency", "thread", "sql", "queryset", "metaclass", "cache"))
        or len(text) > 1800
    )
    complexity_tier = "MULTI_FILE_HIGH_RISK" if high_risk_signals else "SINGLE_UNIT"

    return CompiledSpec(
        speech_act=speech_act,
        complexity_tier=complexity_tier,
        mentioned_files=mentioned_files,
        mentioned_symbols=mentioned_symbols,
        mentioned_exceptions=mentioned_exceptions,
        traceback_anchors=tb_anchors,
        positive_constraints=positive[:8],
        negated_constraints=negated[:8],
        demorgan_warnings=demorgan_warnings[:6],
        error_messages=error_messages,
        prose_keywords=prose_keywords,
    )
