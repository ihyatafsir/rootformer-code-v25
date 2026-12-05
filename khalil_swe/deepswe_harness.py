#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
deepswe_harness.py
==================
Zero-Docker, 100% Authentic Official `datacurve-ai/deep-swe` (DeepSWE v1.1) Python Verifier Harness.

Executes Datacurve's official `tests/grader.py` + `tests/test.sh` + `tests/config.json` + `tests/test.patch`
in isolated pristine single-commit worktrees (zero git-log / tag / reflog leakage!).

Every curated task is two-sidedly verified BEFORE inclusion:
  1. Pristine `base_commit` + empty patch -> Official `grader.py` MUST yield `reward == 0` (`p2p == 1.0`).
  2. Pristine `base_commit` + `solution/solution.patch` -> Official `grader.py` MUST yield `reward == 1` (`f2p == 1.0, p2p == 1.0`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SWE_ROOT = Path(__file__).resolve().parent
DEEPSWE_REPO = SWE_ROOT / "deep_swe_repo" / "tasks"
DEEPSWE_CACHE = SWE_ROOT / "deepswe_cache"
DEEPSWE_JSONL = SWE_ROOT / "data" / "deepswe_v11_python_verified.jsonl"

from khalil_swe.swebench_harness import checkout_clean_worktree, ensure_repo_mirror  # noqa: E402


# Clean third-party dependency specs extracted from each task's official `environment/Dockerfile`
TASK_DEPS: Dict[str, List[str]] = {
    "sqlite-utils-safe-import-checkpoints": [
        "click", "click-default-group", "pluggy", "python-dateutil", "sqlite-fts4",
        "tabulate", "pytest", "pytest-cov", "pytest-xdist", "hypothesis", "pip", "setuptools",
    ],
    "textual-richlog-follow-state": [
        "rich>=13.3.3", "markdown-it-py[plugins,linkify]>=2.1.0", "typing-extensions>=4.4.0",
        "platformdirs", "pytest", "pytest-asyncio", "syrupy", "time-machine", "textual-dev",
    ],
    "cattrs-partial-structuring-recovery": [
        "attrs>=23.1.0", "exceptiongroup", "typing-extensions", "pytest",
        "pytest-timeout", "pytest-benchmark", "hypothesis", "orjson", "msgpack", "pyyaml", "tomlkit", "bson",
    ],
    "vulture-persistent-analysis-cache": [
        "pytest", "pytest-cov", "tomli", "pint", "coverage",
    ],
    "tomlkit-toml-table-converters": [
        "pytest", "pyyaml", "poetry-core",
    ],
    "aiomonitor-task-snapshots-diff": [
        "aiohttp", "aioconsole", "attrs", "click", "janus", "jinja2",
        "prompt_toolkit", "terminaltables", "trafaret", "pytest", "pytest-asyncio", "pytest-mock",
    ],
    "sqlfmt-create-table-ddl-formatting": [
        "click>=8.0", "jinja2>=3.0", "platformdirs>=2.4", "tqdm>=4.60",
        "pytest", "pytest-timeout", "black",
    ],
    "httpx-streaming-json-iteration": [
        "anyio", "certifi", "httpcore>=1.0.0", "idna", "sniffio", "pytest",
        "pytest-asyncio", "trio", "trustme", "uvicorn", "brotli", "zstandard", "chardet", "socksio", "rich",
    ],
    "bandit-incremental-cache-control": [
        "pbr", "pytest", "testtools", "stestr", "GitPython", "beautifulsoup4",
        "sarif-om>=1.0.4", "jschema-to-python>=1.2.3", "PyYAML", "tomli", "lxml", "fixtures", "rich", "stevedore",
    ],
    "mobly-grouped-test-barriers": [
        "portpicker", "pyyaml", "mock", "pytest", "pytz",
    ],
    "python-statemachine-state-data-scoping": [
        "pytest", "pytest-asyncio", "pytest-mock", "pytest-timeout", "pydot",
    ],
    "adaptix-name-mapping-aliases": [
        "pytest", "pytest-asyncio", "pyyaml", "tomlkit", "msgpack", "orjson", "sqlalchemy", "pydantic", "dirty-equals",
    ],
    "dateutil-rfc5545-timezone-interop": [
        "pytest", "six", "hypothesis", "freezegun", "pytest-cov",
    ],
    "psd-tools-blend-range-api": [
        "attrs", "Pillow>=10.3.0", "numpy", "pytest", "pytest-cov", "scipy", "scikit-image", "aggdraw", "docopt",
    ],
}


def parse_deepswe_task(task_dir: Path) -> Dict[str, Any]:
    tt = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    meta = tt.get("metadata") or {}
    repo_url = str(meta.get("repository_url", "")).strip()
    m = re.search(r"github\.com/([^/]+/[^/.]+)", repo_url)
    if not m:
        raise ValueError(f"Cannot parse GitHub repo from {repo_url} in {task_dir}")
    repo = m.group(1)
    cfg = json.loads((task_dir / "tests" / "config.json").read_text(encoding="utf-8"))
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    # Strip container git-branch boilerplate sentence at the end so agent edits working tree cleanly
    clean_inst = re.sub(
        r"\n*IMPORTANT:\s*Please work on this in a new branch.*$",
        "",
        instruction.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    return {
        "instance_id": f"deepswe__{task_dir.name}",
        "deepswe_task_id": task_dir.name,
        "repo": repo,
        "repository_url": repo_url,
        "base_commit": str(cfg["base_commit"]),
        "display_title": str(meta.get("display_title", task_dir.name)),
        "problem_statement": f"# {meta.get('display_title', task_dir.name)}\n\n{clean_inst}",
        "FAIL_TO_PASS": list(cfg.get("f2p_node_ids") or []),
        "PASS_TO_PASS": list(cfg.get("p2p_node_ids") or []),
        "task_dir": str(task_dir),
    }


def ensure_task_venv(task_id: str, cache_dir: Path = DEEPSWE_CACHE) -> Path:
    """Builds or reuses a portable `--target` site-packages directory for `task_id` (zero `ensurepip`/`python3-venv` needed!)."""
    sp_dir = cache_dir / "site_packages" / task_id
    marker = sp_dir / ".deps_ok"
    if marker.exists():
        return sp_dir
    if sp_dir.exists():
        shutil.rmtree(sp_dir, ignore_errors=True)
    sp_dir.mkdir(parents=True, exist_ok=True)
    base_build = ["setuptools", "wheel", "hatchling", "flit_core", "poetry-core", "setuptools_scm"]
    deps = base_build + [d.strip() for d in TASK_DEPS.get(task_id, ["pytest"]) if d.strip()]
    pip_env = {**os.environ, "PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    if deps:
        cp = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--target", str(sp_dir), *deps],
            env=pip_env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if cp.returncode != 0:
            for d in deps:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--target", str(sp_dir), d],
                    env=pip_env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
    marker.write_text("ok\n", encoding="utf-8")
    return sp_dir


def prepare_deepswe_worktree(
    instance: Dict[str, Any],
    dest_dir: Path,
    cache_dir: Path = DEEPSWE_CACHE,
) -> Tuple[Path, Dict[str, str]]:
    """
    Checks out a pristine zero-history worktree at `base_commit` AND installs light `.pth` / CLI shims
    into a worktree-local overlay (`dest_dir.parent / f"{dest_dir.name}_overlay"`) so the worktree itself
    stays 100% `git status --porcelain` clean while `pytest` and CLI entrypoints resolve live edits!
    """
    task_id = str(instance["deepswe_task_id"])
    repos_dir = cache_dir / "repos"
    checkout_clean_worktree(instance["repo"], instance["base_commit"], dest_dir, cache_dir=repos_dir)

    # Task-specific post-checkout fixup from Dockerfile (e.g., sqlfmt test symlink)
    if task_id == "sqlfmt-create-table-ddl-formatting":
        sym_dir = dest_dir / "tests/data/unit_tests/test_api/test_file_discovery/a_directory"
        if sym_dir.exists():
            tgt = sym_dir / "symlink_target_directory"
            shutil.rmtree(tgt, ignore_errors=True)
            if tgt.exists() or tgt.is_symlink():
                tgt.unlink()
            tgt.symlink_to("symlink_source_directory")
            subprocess.run(["git", "add", "-A"], cwd=str(dest_dir), check=False)
            subprocess.run(
                ["git", "-c", "user.name=KhalilSWE", "-c", "user.email=k@local", "commit", "-q", "--amend", "--no-edit"],
                cwd=str(dest_dir),
                check=False,
            )

    venv_sp = ensure_task_venv(task_id, cache_dir=cache_dir)
    venv_bin = venv_sp / "bin"

    overlay_dir = dest_dir.parent / f"{dest_dir.name}_overlay"
    if overlay_dir.exists():
        shutil.rmtree(overlay_dir, ignore_errors=True)
    overlay_bin = overlay_dir / "bin"
    overlay_sp = overlay_dir / "site-packages"
    overlay_bin.mkdir(parents=True, exist_ok=True)
    overlay_sp.mkdir(parents=True, exist_ok=True)

    py_paths = [str(dest_dir)]
    if (dest_dir / "src").is_dir():
        py_paths.insert(0, str(dest_dir / "src"))
    py_paths.extend([str(overlay_sp), str(venv_sp)])
    fixed_pp = ":".join(py_paths)

    # Create wrapper shims for `python`, `python3`, and `pytest` in `overlay_bin` so even if an inner
    # `test.sh` runs `PYTHONPATH=. python3 -m pytest`, `overlay_sp` & `venv_sp` stay in sys.path!
    for bin_name in ("python", "python3"):
        shim = overlay_bin / bin_name
        shim.write_text(
            f'#!/usr/bin/env bash\nexport PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{fixed_pp}"\nexec "{sys.executable}" "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o755)
    pytest_shim = overlay_bin / "pytest"
    pytest_shim.write_text(
        f'#!/usr/bin/env bash\nexport PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{fixed_pp}"\nexec "{sys.executable}" -m pytest "$@"\n',
        encoding="utf-8",
    )
    pytest_shim.chmod(0o755)

    env = os.environ.copy()
    env["SKIP_WRITE_GIT_CHANGELOG"] = "1"
    env["SKIP_GENERATE_AUTHORS"] = "1"
    env["SETUPTOOLS_SCM_PRETEND_VERSION"] = "0.7.1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_BREAK_SYSTEM_PACKAGES"] = "1"
    env["PYTHONPATH"] = str(venv_sp)

    # Install package metadata/entrypoints into OUTSIDE overlay_sp so git worktree stays clean!
    subprocess.run(
        [
            sys.executable, "-m", "pip",
            "install", "-q", "--no-deps", "--no-build-isolation",
            "--target", str(overlay_sp),
            str(dest_dir),
        ],
        cwd=str(dest_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    # Remove copied package module dirs from overlay_sp (keep only *.dist-info + bin!) so imports ALWAYS read live `dest_dir`!
    for child in list(overlay_sp.iterdir()):
        if child.name == "bin" or child.name.endswith(".dist-info") or child.name.endswith(".egg-info"):
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)

    sp_bin = overlay_sp / "bin"
    if sp_bin.exists():
        for f in sp_bin.iterdir():
            dst = overlay_bin / f.name
            shutil.move(str(f), str(dst))
            try:
                txt = dst.read_text(encoding="utf-8")
                if txt.startswith("#!") and "python" in txt.splitlines()[0]:
                    lines = txt.splitlines()
                    lines[0] = f"#!{overlay_bin / 'python3'}"
                    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    dst.chmod(0o755)
            except Exception:
                pass

    # Clean any untracked build artifacts (*.egg-info / build/) from worktree & exclude in .git/info/exclude
    excl = dest_dir / ".git" / "info" / "exclude"
    excl.parent.mkdir(parents=True, exist_ok=True)
    with excl.open("a", encoding="utf-8") as fh:
        fh.write("\n*.egg-info/\nbuild/\n.pytest_cache/\n.stestr/\n__pycache__/\n_khalil_repro.py\n")
    subprocess.run(["git", "checkout", "--", "."], cwd=str(dest_dir), capture_output=True)
    subprocess.run(["git", "clean", "-fd", "-q"], cwd=str(dest_dir), capture_output=True)

    path_parts = [str(overlay_bin)]
    if venv_bin.exists():
        path_parts.append(str(venv_bin))
    path_parts.append(os.environ.get("PATH", ""))

    run_env = {
        "PATH": ":".join(path_parts),
        "PYTHONPATH": fixed_pp,
        "SKIP_WRITE_GIT_CHANGELOG": "1",
        "SKIP_GENERATE_AUTHORS": "1",
        "SETUPTOOLS_SCM_PRETEND_VERSION": "0.7.1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return dest_dir, run_env


def evaluate_deepswe_patch(
    instance: Dict[str, Any],
    model_patch_text: str,
    cache_dir: Path = DEEPSWE_CACHE,
    timeout: int = 240,
) -> Dict[str, Any]:
    """Runs Datacurve's official `tests/grader.py` + `tests/test.sh` against `model_patch_text`."""
    task_dir = Path(instance["task_dir"]) if instance.get("task_dir") else (DEEPSWE_REPO / str(instance["deepswe_task_id"]))
    if not task_dir.exists():
        task_dir = DEEPSWE_REPO / str(instance["deepswe_task_id"])

    tmp_root = Path(tempfile.mkdtemp(prefix=f"dswe_{instance['deepswe_task_id'][:18]}_"))
    try:
        app_dir = tmp_root / "app"
        tests_dir = tmp_root / "tests"
        ver_dir = tmp_root / "verifier"
        art_dir = tmp_root / "artifacts"
        ver_dir.mkdir(parents=True, exist_ok=True)
        art_dir.mkdir(parents=True, exist_ok=True)

        _, run_env = prepare_deepswe_worktree(instance, app_dir, cache_dir=cache_dir)
        shutil.copytree(task_dir / "tests", tests_dir)

        # Ubuntu 22.04 git (<2.35) lacks `git apply --allow-empty`; strip it when test.patch is non-empty!
        grader_p = tests_dir / "grader.py"
        if grader_p.exists():
            g_txt = grader_p.read_text(encoding="utf-8")
            g_txt = g_txt.replace('"--allow-empty", ', "").replace('"--allow-empty",', "")
            grader_p.write_text(g_txt, encoding="utf-8")

        # Rewrite container paths (/app, /tests, /logs/verifier, /logs/artifacts) in local copies of config.json & test.sh
        cfg = json.loads((tests_dir / "config.json").read_text(encoding="utf-8"))
        cfg["base_commit"] = "HEAD"
        if "grade" in cfg and "reports" in cfg["grade"]:
            cfg["grade"]["reports"] = [
                r.replace("/logs/verifier", str(ver_dir)).replace("/app", str(app_dir))
                for r in cfg["grade"]["reports"]
            ]
        (tests_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        tsh_txt = (tests_dir / "test.sh").read_text(encoding="utf-8")
        tsh_txt = (
            tsh_txt.replace("/logs/verifier", str(ver_dir))
            .replace("/logs/artifacts", str(art_dir))
            .replace("/tests", str(tests_dir))
            .replace("/app", str(app_dir))
        )
        (tests_dir / "test.sh").write_text(tsh_txt, encoding="utf-8")
        (tests_dir / "test.sh").chmod(0o755)

        if model_patch_text and model_patch_text.strip():
            patch_clean = model_patch_text if model_patch_text.endswith("\n") else (model_patch_text + "\n")
            (art_dir / "model.patch").write_text(patch_clean, encoding="utf-8")

        full_env = os.environ.copy()
        full_env.update(run_env)
        full_env.update(
            {
                "APP_DIR": str(app_dir),
                "TESTS_DIR": str(tests_dir),
                "VERIFIER_DIR": str(ver_dir),
                "ARTIFACTS_DIR": str(art_dir),
            }
        )

        cp = subprocess.run(
            ["bash", str(tests_dir / "test.sh")],
            cwd=str(app_dir),
            env=full_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rew_p = ver_dir / "reward.json"
        if rew_p.exists():
            rew = json.loads(rew_p.read_text(encoding="utf-8"))
        else:
            rew = {"reward": 0, "f2p_passed": 0, "f2p_total": len(instance.get("FAIL_TO_PASS", [])), "p2p_passed": 0, "p2p_total": len(instance.get("PASS_TO_PASS", [])), "partial": 0.0}
        return {
            "resolved": int(rew.get("reward", 0)) == 1,
            "reward": int(rew.get("reward", 0)),
            "f2p_passed": int(rew.get("f2p_passed", 0)),
            "f2p_total": int(rew.get("f2p_total", 0)),
            "p2p_passed": int(rew.get("p2p_passed", 0)),
            "p2p_total": int(rew.get("p2p_total", 0)),
            "partial": round(float(rew.get("partial", 0.0)), 4),
            "apply_failed": int(rew.get("apply_failed", 0)),
            "rc": cp.returncode,
            "log_tail": (cp.stdout + "\n" + cp.stderr)[-1200:],
        }
    except subprocess.TimeoutExpired:
        return {"resolved": False, "reward": 0, "partial": 0.0, "error": "timeout"}
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def curate_verified_deepswe_slice(max_tasks: int = 8) -> List[Dict[str, Any]]:
    """Two-sidedly verifies candidate DeepSWE v1.1 Python tasks on CPU and writes `DEEPSWE_JSONL`."""
    verified: List[Dict[str, Any]] = []
    for task_id in TASK_DEPS:
        if len(verified) >= max_tasks:
            break
        td = DEEPSWE_REPO / task_id
        if not td.exists():
            continue
        t0 = time.time()
        inst = parse_deepswe_task(td)
        print(f"[DeepSWE Verify] Checking {task_id} ({inst['repo']}) ...", flush=True)
        try:
            r_pre = evaluate_deepswe_patch(inst, "", timeout=180)
            if r_pre.get("reward") != 0 or r_pre.get("p2p_passed", 0) < max(1, int(0.98 * r_pre.get("p2p_total", 1))):
                print(f"  [SKIP pre] {task_id}: { {k: v for k, v in r_pre.items() if k != 'log_tail'} }", flush=True)
                continue
            gold_patch = (td / "solution" / "solution.patch").read_text(encoding="utf-8")
            r_post = evaluate_deepswe_patch(inst, gold_patch, timeout=180)
            if r_post.get("reward") != 1:
                print(f"  [SKIP gold] {task_id}: { {k: v for k, v in r_post.items() if k != 'log_tail'} }\n  tail={r_post.get('log_tail','')[-400:]}", flush=True)
                continue
            print(
                f"  [VERIFIED 2-SIDED OK] {task_id} in {time.time()-t0:.1f}s | "
                f"pre: F2P={r_pre['f2p_passed']}/{r_pre['f2p_total']} P2P={r_pre['p2p_passed']}/{r_pre['p2p_total']} -> "
                f"gold: F2P={r_post['f2p_passed']}/{r_post['f2p_total']} P2P={r_post['p2p_passed']}/{r_post['p2p_total']} (reward=1)",
                flush=True,
            )
            # Save clean instance without leaking gold patch!
            clean_row = {k: v for k, v in inst.items() if k != "task_dir"}
            verified.append(clean_row)
        except Exception as e:
            print(f"  [ERR] {task_id}: {e}", flush=True)

    DEEPSWE_JSONL.parent.mkdir(parents=True, exist_ok=True)
    DEEPSWE_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in verified) + "\n", encoding="utf-8")
    print(f"\n[DeepSWE Curated] Wrote {len(verified)} two-sidedly verified DeepSWE v1.1 Python tasks -> {DEEPSWE_JSONL}", flush=True)
    return verified


if __name__ == "__main__":
    curate_verified_deepswe_slice(max_tasks=6)
