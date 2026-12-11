#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
zajjaji_debugger.py
===================
Implements:
  - **ZH-01** (Al-Zajjājī, *Ḥurūf al-Maʿānī* L37–40): Counterfactual Dual Operators (*Law* vs. *Lawlā*)
    — structures debugging into:
      * *Lawlā* (blocker check): confirm the bug via either a targeted failing repo test (`run_tests`
        using Django `tests/runtests.py` or `pytest`) OR a standalone `run_reproducer` script;
      * *Law* (necessity/sufficiency check): verify the edit flips the failing check `FAIL -> PASS` AND
        preserves existing repository unit tests.
    In v2, auto-detects Django (`tests/runtests.py`) vs `pytest`, auto-bootstraps minimal Django
    `settings.configure()` + `django.setup()` when standalone scripts hit `ImproperlyConfigured`,
    recognizes pre-edit failing `run_tests` commands as valid *Lawlā* counterfactual witnesses, and
    prevents >2-turn reproducer deadlocks!
  - **JS-05** (Ibn Jinnī, *Sirr Ṣināʿat al-Iʿrāb* L260): Anti-Cascaded Mutation Guard (*Manʿ Tawālī Iʿlālayn*)
    — prevents blindly stacking consecutive edits on the same file without intermediate execution verification.
  - **JK-03** (Ibn Jinnī, *al-Khaṣāʾiṣ* L1861–1867): Goal-Monotonicity Lock (*Imtināʿ min Naqḍ al-Gharaḍ*)
    — automatically snapshots & rolls back whenever a candidate edit breaks a previously passing locked test!
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .azhari_witness import AzhariWitnessLedger, WitnessCheckResult


_DJANGO_AUTO_BOOTSTRAP = """import os, django
from django.conf import settings as _dj_settings
if not _dj_settings.configured and not os.environ.get("DJANGO_SETTINGS_MODULE"):
    _dj_settings.configure(
        DEBUG=True,
        SECRET_KEY="khalil-swe-repro",
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
            "django.contrib.auth",
            "django.contrib.sessions",
            "django.contrib.messages",
            "django.contrib.admin",
        ],
        DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}},
        DEFAULT_AUTO_FIELD="django.db.models.BigAutoField",
        USE_TZ=True,
        TIME_ZONE="UTC",
        MIDDLEWARE=[],
        ROOT_URLCONF="",
        TEMPLATES=[{"BACKEND": "django.template.backends.django.DjangoTemplates", "APP_DIRS": True}],
    )
    django.setup()
"""


@dataclass
class EditTransactionResult:
    applied: bool
    rolled_back: bool
    status: str
    message: str
    diff_preview: str = ""


class ZajjajiCounterfactualDebugger:
    """Enforces ZH-01 (Law/Lawla), JS-05 (anti-cascaded edits), and JK-03 (monotonic rollback)."""

    def __init__(
        self,
        repo_root: Path,
        witness: AzhariWitnessLedger,
        python_exe: str = "python3",
        extra_env: Optional[Dict[str, str]] = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.witness = witness
        self.python_exe = python_exe
        self.extra_env = dict(extra_env or {})
        # JS-05 state: tracks files & exact edited line spans modified since last test execution
        self.unverified_edits_by_file: Dict[str, int] = {}
        self.unverified_spans_by_file: Dict[str, List[Tuple[int, int]]] = {}
        #ZH-01 state: tracks reproducer script / failing repo test + baseline failing state
        self.repro_script_path: Optional[Path] = None
        self.repro_confirmed_failing: bool = False
        self.repro_now_passing: bool = False
        self.repro_attempts: int = 0
        self.consecutive_repro_failures: int = 0
        self.failing_baseline_commands: List[str] = []
        # JK-03 monotonic baseline: test commands that have previously passed
        self.locked_passing_commands: List[str] = []
        # Last known good file contents for instant rollback
        self._last_snapshot: Dict[str, str] = {}

    @property
    def is_django_repo(self) -> bool:
        return (self.repo_root / "tests" / "runtests.py").is_file() and (self.repo_root / "django").is_dir()

    def detect_repo_test_runner_hint(self) -> str:
        """Returns a concrete, repo-specific test-runner cheat sheet (Python/Django/SymPy/JS-TS/Go/Rust)."""
        if self.is_django_repo:
            return (
                "[REPO TEST RUNNER]: Django repository detected! Prefer `run_tests` with Django's official runner:\n"
                "  `python3 tests/runtests.py <module_label> --parallel=1 -v 2` "
                "(e.g. `python3 tests/runtests.py migrations.test_writer --parallel=1`).\n"
                "  Note: module labels are relative to `tests/` (strip `tests/` prefix and `.py` suffix)!"
            )
        if (self.repo_root / "sympy").is_dir():
            return (
                "[REPO TEST RUNNER]: SymPy repository detected! Run targeted tests with:\n"
                "  `python3 -m pytest sympy/<subpkg>/tests/test_<name>.py -k <test_func>` or `run_reproducer`."
            )
        pkg_json = self.repo_root / "package.json"
        if pkg_json.is_file():
            try:
                pkg = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
                scripts = pkg.get("scripts") or {}
                test_s = str(scripts.get("test", ""))
                if "vitest" in test_s:
                    return "[REPO TEST RUNNER]: Node/TypeScript (Vitest) repo — use `npx vitest run <test_file>` or `npm test`."
                if "jest" in test_s:
                    return "[REPO TEST RUNNER]: Node/TypeScript (Jest) repo — use `npx jest <test_file>` or `npm test`."
                return "[REPO TEST RUNNER]: Node/TypeScript repo — use `npm test -- <pattern>` in `run_tests`."
            except Exception:
                return "[REPO TEST RUNNER]: Node/TypeScript repo — use `npm test` in `run_tests`."
        if (self.repo_root / "go.mod").is_file():
            return "[REPO TEST RUNNER]: Go repository detected! Use `go test -v ./<pkg> -run <TestName>` in `run_tests`."
        if (self.repo_root / "Cargo.toml").is_file():
            return "[REPO TEST RUNNER]: Rust repository detected! Use `cargo test <test_name> -- --nocapture` in `run_tests`."
        return (
            "[REPO TEST RUNNER]: Standard Python repository — use `python3 -m pytest -q <path/to/test_file.py> -k <name>` "
            "in `run_tests` or a minimal script in `run_reproducer`."
        )

    def _normalize_django_test_cmd(self, cmd: str) -> str:
        """
        Automatically fixes common LLM syntax slips when calling Django `tests/runtests.py`, e.g.:
          `python3 tests/runtests.py tests/migrations/test_writer.py`
        -> `python3 tests/runtests.py migrations.test_writer --parallel=1`
        """
        if not self.is_django_repo or "runtests.py" not in cmd:
            return cmd
        try:
            parts = shlex.split(cmd)
        except ValueError:
            return cmd
        seen_rt = False
        new_parts: List[str] = []
        has_parallel = False
        for tok in parts:
            if "runtests.py" in tok:
                seen_rt = True
                new_parts.append(tok)
                continue
            if tok.startswith("--parallel"):
                has_parallel = True
                new_parts.append(tok)
                continue
            if seen_rt and not tok.startswith("-"):
                t_norm = tok.lstrip("./").replace("\\", "/")
                if t_norm.startswith("tests/") or t_norm.endswith(".py") or "/" in t_norm:
                    if t_norm.startswith("tests/"):
                        t_norm = t_norm[len("tests/") :]
                    if t_norm.endswith(".py"):
                        t_norm = t_norm[:-3]
                    segs = [s for s in t_norm.split("/") if s]
                    if len(segs) >= 2 and segs[-1] in ("tests", "__init__"):
                        segs = segs[:-1]
                    if segs:
                        tok = ".".join(segs)
            new_parts.append(tok)
        if seen_rt and not has_parallel:
            new_parts.append("--parallel=1")
        return " ".join(shlex.quote(p) for p in new_parts)

    def _run_shell(self, cmd: str, timeout: int = 75) -> Tuple[int, str]:
        pydeps = Path(__file__).resolve().parent / ".pydeps"
        pp_parts = [str(self.repo_root)]
        if (self.repo_root / "src").is_dir():
            pp_parts.insert(0, str(self.repo_root / "src"))
        if self.is_django_repo and (self.repo_root / "tests").is_dir():
            pp_parts.append(str(self.repo_root / "tests"))
        if pydeps.is_dir():
            pp_parts.append(str(pydeps))
        env = os.environ.copy()
        if self.extra_env:
            env.update(self.extra_env)
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            pp_parts.append(existing_pp)
        env["PYTHONPATH"] = ":".join(pp_parts)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            cp = subprocess.run(
                cmd,
                shell=True,
                cwd=str(self.repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return cp.returncode, (cp.stdout or "") + "\n" + (cp.stderr or "")
        except subprocess.TimeoutExpired:
            return 124, f"Command timed out after {timeout}s: {cmd}"

    def run_reproducer(self, script_code: str, timeout: int = 45) -> Tuple[int, str, str]:
        """
        ZH-01 *Lawlā* / *Law* reproducer execution:
        Writes an untracked scratch script (`_khalil_repro.py` outside git diff) and runs it.
        Auto-bootstraps minimal Django settings if a Django standalone script hits `ImproperlyConfigured`.
        """
        self.repro_attempts += 1
        repro_path = self.repo_root / "_khalil_repro.py"
        repro_path.write_text(script_code, encoding="utf-8")
        self.repro_script_path = repro_path
        rc, out = self._run_shell(f"{self.python_exe} _khalil_repro.py", timeout=timeout)

        # Auto-bootstrap Django standalone script if it crashed solely due to unconfigured settings!
        if (
            rc != 0
            and self.is_django_repo
            and "ImproperlyConfigured" in out
            and "settings.configure" not in script_code
            and "DJANGO_SETTINGS_MODULE" not in script_code
        ):
            bootstrapped = _DJANGO_AUTO_BOOTSTRAP + "\n" + script_code
            repro_path.write_text(bootstrapped, encoding="utf-8")
            rc2, out2 = self._run_shell(f"{self.python_exe} _khalil_repro.py", timeout=timeout)
            if "ImproperlyConfigured" not in out2:
                rc, out = rc2, "[Auto-bootstrapped minimal Django settings]\n" + out2

        self.witness.record_command("_khalil_repro.py")
        self.unverified_edits_by_file.clear()
        self.unverified_spans_by_file.clear()

        is_setup_crash = any(
            err in out
            for err in ("ImproperlyConfigured", "AppRegistryNotReady", "OperationalError: no such table", "ModuleNotFoundError")
        )

        if rc != 0 and not is_setup_crash and not self.repro_confirmed_failing and not self.active_modified_files():
            self.repro_confirmed_failing = True
            self.consecutive_repro_failures = 0
            status = "LAWLA_CONFIRMED_BUG_REPRODUCED (exit!=0 on unmodified base)"
        elif rc == 0 and self.active_modified_files():
            self.repro_now_passing = True
            self.consecutive_repro_failures = 0
            if self.repro_confirmed_failing:
                status = "LAW_CONFIRMED_FIX_FLIPPED_FAIL_TO_PASS (exit==0 after patch!)"
            else:
                status = "REPRO_PASSED_POST_PATCH (exit==0 on active patch!)"
        elif rc == 0:
            self.consecutive_repro_failures = 0
            status = "REPRO_PASSED (exit==0)"
        else:
            self.consecutive_repro_failures += 1
            status = f"REPRO_FAILED (exit=={rc})"
            if is_setup_crash and self.is_django_repo:
                status += (
                    " — HINT: Standalone script hit Django app/DB setup error! "
                    "Use `run_tests` with `python3 tests/runtests.py <app_label> --parallel=1` instead, "
                    "or proceed directly to `apply_edit` on the read file + `run_tests`!"
                )
            elif self.consecutive_repro_failures >= 2 and self.active_modified_files():
                status += (
                    f" — [QR-02 / RZ-01 REPRO LOOP GUARD (streak={self.consecutive_repro_failures})]: "
                    "Stop fighting standalone reproducer imports/assertions! Verify your patch with `run_tests` "
                    "on the repository's real test suite, OR inspect the failing code & refine `apply_edit`."
                )
            elif self.repro_attempts >= 2 and not self.active_modified_files():
                status += " — Proceed to `apply_edit` on the localized bug and verify with `run_tests`!"
        return rc, out, status

    def run_test_command(self, cmd: str, lock_on_pass: bool = True, timeout: int = 90) -> Tuple[int, str]:
        """
        Runs a targeted repo test command; auto-normalizes Django `runtests.py` paths, clears JS-05 edit lock,
        records JK-03 passing baseline, AND tracks ZH-01 Lawlā/Law transitions across Python/JS/Go/Rust runners!
        """
        norm_cmd = self._normalize_django_test_cmd(cmd.strip())
        rc, out = self._run_shell(norm_cmd, timeout=timeout)
        self.witness.record_command(norm_cmd)
        self.unverified_edits_by_file.clear()
        self.unverified_spans_by_file.clear()
        self.consecutive_repro_failures = 0

        modified = bool(self.active_modified_files())
        if rc != 0 and not modified:
            if any(
                tok in out
                for tok in ("FAIL:", "FAILED", "AssertionError", "ERROR:", "--- FAIL:", "test result: FAILED", "FAIL ")
            ):
                self.repro_confirmed_failing = True
                if norm_cmd not in self.failing_baseline_commands:
                    self.failing_baseline_commands.append(norm_cmd)
        elif rc == 0:
            if modified:
                if self.repro_confirmed_failing or self.failing_baseline_commands:
                    self.repro_now_passing = True
            if lock_on_pass and norm_cmd not in self.locked_passing_commands:
                self.locked_passing_commands.append(norm_cmd)
        return rc, out

    def revert_file(self, rel_path: str) -> str:
        rp = rel_path.strip().lstrip("./").replace("\\", "/")
        in_head = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{rp}"],
            cwd=str(self.repo_root),
            capture_output=True,
        ).returncode == 0
        if in_head:
            subprocess.run(["git", "checkout", "--", rp], cwd=str(self.repo_root), capture_output=True)
            msg = f"Reverted `{rp}` to clean base commit."
        else:
            subprocess.run(["git", "reset", "-q", "--", rp], cwd=str(self.repo_root), capture_output=True)
            full = (self.repo_root / rp).resolve()
            try:
                full.relative_to(self.repo_root)
                if full.is_file():
                    full.unlink()
            except ValueError:
                pass
            msg = f"Removed newly created file `{rp}` from working tree."
        self.unverified_edits_by_file.pop(rp, None)
        self.unverified_spans_by_file.pop(rp, None)
        return msg

    def apply_guarded_edit(
        self,
        rel_path: str,
        old_text: str,
        new_text: str,
        enforce_js05: bool = True,
        auto_check_locked_tests: bool = True,
    ) -> EditTransactionResult:
        """
        Applies a single surgical edit protected by:
          1. AZ-01 Witness Precondition (must have read file & span; unique match; valid Python AST + schema check)
          2. JS-05 Anti-Cascaded Mutation Guard (blocks >1 consecutive unverified edit on same file)
          3. JK-03 Monotonicity Check (if locked passing tests regress, auto-rolls back!)
        """
        rp = rel_path.strip().lstrip("./").replace("\\", "/")

        # Guard 1: AZ-01 + AZ-03 Tawaqquf & AST Pre-Check (run first so we know exact target line span!)
        wchk: WitnessCheckResult = self.witness.verify_edit_precondition(rp, old_text, new_text)
        if not wchk.allowed:
            return EditTransactionResult(
                applied=False,
                rolled_back=False,
                status=wchk.status,
                message=wchk.reason,
            )

        full = self.repo_root / rp
        prev_content = full.read_text(encoding="utf-8", errors="replace")
        pos_idx = prev_content.index(old_text)
        span_start = prev_content[:pos_idx].count("\n") + 1
        span_end = span_start + old_text.count("\n")

        # Guard 2: Span-Aware JS-05 Anti-Cascaded Mutation Guard (*Manʿ Tawālī Iʿlālayn*):
        # Blocks overlapping unverified edits to the SAME/NEARBY lines (<=10 lines apart) OR >2 total
        # unverified hunks in the same file, while cleanly permitting a 2-hunk edit (e.g. import/helper + caller)!
        if enforce_js05 and self.unverified_edits_by_file.get(rp, 0) >= 1:
            prev_spans = self.unverified_spans_by_file.get(rp, [])
            overlaps_near = any(
                (span_start <= pe + 10 and span_end >= ps - 10) for ps, pe in prev_spans
            )
            if overlaps_near or self.unverified_edits_by_file.get(rp, 0) >= 2:
                return EditTransactionResult(
                    applied=False,
                    rolled_back=False,
                    status="JS05_ANTI_CASCADE_BLOCK",
                    message=(
                        f"ANTI-CASCADE [JS-05]: You already edited overlapping lines in `{rp}` without running a test or reproducer! "
                        f"Run `run_tests` or `run_reproducer` to verify your previous edit before stacking another mutation on `{rp}`."
                    ),
                )

        self._last_snapshot[rp] = prev_content
        updated = prev_content.replace(old_text, new_text, 1)
        full.write_text(updated, encoding="utf-8")
        self.unverified_edits_by_file[rp] = self.unverified_edits_by_file.get(rp, 0) + 1
        self.unverified_spans_by_file.setdefault(rp, []).append((span_start, span_end))
        self.consecutive_repro_failures = 0
        self.repro_now_passing = False

        # Guard 3: JK-03 Goal-Monotonicity Check against previously locked passing tests
        if auto_check_locked_tests and self.locked_passing_commands:
            for locked_cmd in self.locked_passing_commands[-2:]:
                rc, out = self._run_shell(locked_cmd, timeout=60)
                if rc != 0:
                    full.write_text(prev_content, encoding="utf-8")
                    self.unverified_edits_by_file[rp] = max(0, self.unverified_edits_by_file.get(rp, 1) - 1)
                    return EditTransactionResult(
                        applied=False,
                        rolled_back=True,
                        status="JK03_MONOTONIC_ROLLBACK",
                        message=(
                            f"ROLLBACK [JK-03 Imtina' min Naqd al-Gharad]: Edit to `{rp}` broke previously passing "
                            f"test `{locked_cmd}` and was automatically reverted.\nFailure tail:\n{out[-900:]}"
                        ),
                    )
            self.unverified_edits_by_file.clear()
            self.unverified_spans_by_file.clear()

        diff_txt = self.get_clean_git_diff()
        return EditTransactionResult(
            applied=True,
            rolled_back=False,
            status="APPLIED",
            message=f"Applied verified edit to `{rp}` ({wchk.reason}). Next: verify with `run_tests` / `run_reproducer`.",
            diff_preview=diff_txt[-1600:],
        )

    def rollback_all(self) -> None:
        subprocess.run(["git", "checkout", "--", "."], cwd=str(self.repo_root), capture_output=True)
        self.unverified_edits_by_file.clear()
        self.unverified_spans_by_file.clear()
        self.repro_now_passing = False

    def active_modified_files(self) -> List[str]:
        cp = subprocess.run(["git", "diff", "--name-only"], cwd=str(self.repo_root), capture_output=True, text=True)
        return [ln.strip() for ln in cp.stdout.splitlines() if ln.strip() and not ln.strip().startswith("_khalil_")]

    def get_clean_git_diff(self) -> str:
        """Returns clean unified diff of tracked repo files only (never includes `_khalil_repro.py`)."""
        cp = subprocess.run(["git", "diff"], cwd=str(self.repo_root), capture_output=True, text=True)
        return cp.stdout

    def cleanup_scratch(self) -> None:
        repro = self.repo_root / "_khalil_repro.py"
        if repro.exists():
            repro.unlink()
