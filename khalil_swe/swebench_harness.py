#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
swebench_harness.py
===================
Zero-Docker, 100% deterministic official `princeton-nlp/SWE-bench_Verified` evaluation harness
for pure-Python repositories (`django/django`, `sympy/sympy`, `pytest-dev/pytest`, `pallets/flask`,
`psf/requests`).

STRICT ZERO-LEAKAGE GUARANTEE:
- The agent receives ONLY `(instance_id, repo, base_commit, problem_statement)` and a clean git
  worktree checked out at `base_commit`.
- `test_patch`, `patch` (gold), `FAIL_TO_PASS`, and `PASS_TO_PASS` NEVER enter the agent workspace
  until AFTER the agent produces its final `model_patch.diff` and terminates!
- Every curated benchmark task is verified two-sidedly before inclusion:
    1. `base_commit + official test_patch`       -> official `FAIL_TO_PASS` MUST FAIL
    2. `base_commit + gold patch + test_patch`   -> official `FAIL_TO_PASS` + `PASS_TO_PASS` MUST PASS
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SWE_ROOT = Path(__file__).resolve().parent
REPOS_CACHE = SWE_ROOT / "repos_cache"
CURATED_JSONL = SWE_ROOT / "data" / "swebench_verified_purepy_30.jsonl"


def _run(cmd: List[str], cwd: Path, env: Optional[Dict[str, str]] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def ensure_repo_mirror(repo: str, cache_dir: Path = REPOS_CACHE) -> Path:
    """Clones or reuses a local full bare git mirror of `owner/name` (fast zero-network archives)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__")
    mirror = cache_dir / f"{slug}.git"
    if mirror.exists():
        # Discard any broken partial-clone mirror if present
        cfg = mirror / "config"
        if cfg.exists() and "promisor = true" in cfg.read_text(encoding="utf-8", errors="ignore"):
            shutil.rmtree(mirror, ignore_errors=True)
    if not mirror.exists():
        url = f"https://github.com/{repo}.git"
        print(f"[SWE-Harness] Cloning bare mirror {url} -> {mirror} ...", flush=True)
        cp = _run(["git", "clone", "--bare", url, str(mirror)], cwd=cache_dir, timeout=600)
        if cp.returncode != 0:
            raise RuntimeError(f"git clone failed for {repo}: {cp.stderr[-800:]}")
    return mirror


def checkout_clean_worktree(repo: str, base_commit: str, dest_dir: Path, cache_dir: Path = REPOS_CACHE) -> Path:
    """Extracts a pristine, zero-leakage single-commit git repo at `base_commit` via `git archive`."""
    import io
    import tarfile

    mirror = ensure_repo_mirror(repo, cache_dir=cache_dir)
    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Verify commit exists in mirror (fetch if rare PR commit)
    chk = _run(["git", "--git-dir", str(mirror), "cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=dest_dir, timeout=30)
    if chk.returncode != 0:
        _run(["git", "--git-dir", str(mirror), "fetch", "origin", base_commit], cwd=dest_dir, timeout=180)

    arch = subprocess.run(
        ["git", "--git-dir", str(mirror), "archive", "--format=tar", base_commit],
        capture_output=True,
        timeout=120,
    )
    if arch.returncode != 0:
        raise RuntimeError(f"git archive {base_commit} failed: {arch.stderr.decode('utf-8', 'replace')[-600:]}")

    with tarfile.open(fileobj=io.BytesIO(arch.stdout), mode="r:") as tf:
        tf.extractall(path=dest_dir)

    # Initialize a clean single-commit git repo (ZERO future commits, ZERO branches/tags, clean `git diff`!)
    _run(["git", "init", "-q"], cwd=dest_dir, timeout=30)
    _run(["git", "add", "-A"], cwd=dest_dir, timeout=120)
    _run(
        [
            "git",
            "-c", "user.name=KhalilSWE",
            "-c", "user.email=khalilswe@local",
            "commit", "-q", "-m", f"base snapshot {base_commit[:10]}",
        ],
        cwd=dest_dir,
        timeout=120,
    )
    return dest_dir


def _extract_test_files_from_patch(test_patch: str) -> List[str]:
    files = []
    for line in test_patch.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p not in files:
                files.append(p)
    return files


def _django_test_labels(test_patch: str, f2p: List[str], p2p: List[str]) -> List[str]:
    """Converts official Django SWE-bench test paths into `tests/runtests.py` module labels."""
    labels: List[str] = []
    # Prefer exact modified test modules from `test_patch`
    for path in _extract_test_files_from_patch(test_patch):
        if path.startswith("tests/") and path.endswith(".py"):
            mod = path[len("tests/") : -len(".py")].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            if mod and mod not in labels:
                labels.append(mod)
    if labels:
        return labels
    # Fallback: parse `test_foo (module.ClassName)` format
    for t in f2p + p2p[:10]:
        m = re.search(r"\(([^)]+)\)", t)
        if m:
            parts = m.group(1).split(".")
            if len(parts) >= 2:
                mod = ".".join(parts[:-1])
                if mod not in labels:
                    labels.append(mod)
    return labels


def _run_repo_tests(
    repo: str,
    worktree: Path,
    test_patch: str,
    f2p: List[str],
    p2p: List[str],
    python_exe: str,
    timeout: int = 120,
) -> Tuple[bool, str]:
    """Runs official FAIL_TO_PASS + PASS_TO_PASS tests cleanly without Docker."""
    pydeps = SWE_ROOT / ".pydeps"
    base_pp = f"{worktree}:{pydeps}" if pydeps.is_dir() else str(worktree)
    env = {"PYTHONPATH": base_pp, "PYTHONDONTWRITEBYTECODE": "1"}
    if repo == "django/django":
        labels = _django_test_labels(test_patch, f2p, p2p)
        if not labels:
            return False, "No Django test labels resolved"
        cmd = [python_exe, "tests/runtests.py", "--verbosity=2", "--parallel=1", *labels]
        cp = _run(cmd, cwd=worktree, env=env, timeout=timeout)
        out = (cp.stdout or "") + "\n" + (cp.stderr or "")
        # Strict check: exit code 0 AND at least one Ran N tests OK
        ok = (cp.returncode == 0) and ("OK" in out) and ("FAILED" not in out)
        return ok, out[-4000:]

    if repo == "sympy/sympy":
        test_files = [p for p in _extract_test_files_from_patch(test_patch) if p.endswith(".py")]
        if not test_files:
            return False, "No SymPy test files resolved"
        # Run pytest on exact test functions in F2P + P2P (or whole modified test file if small)
        node_ids: List[str] = []
        if len(f2p) + len(p2p) <= 120 and len(test_files) == 1:
            for tn in f2p + p2p:
                if "::" in tn:
                    node_ids.append(tn)
                else:
                    node_ids.append(f"{test_files[0]}::{tn}")
            cmd = [python_exe, "-m", "pytest", "-q", "--tb=short", *node_ids]
        else:
            cmd = [python_exe, "-m", "pytest", "-q", "--tb=short", *test_files]
        cp = _run(cmd, cwd=worktree, env=env, timeout=timeout)
        out = (cp.stdout or "") + "\n" + (cp.stderr or "")
        ok = (cp.returncode == 0) and ("passed" in out) and ("failed" not in out.lower())
        return ok, out[-4000:]

    if repo in (
        "pytest-dev/pytest",
        "pallets/flask",
        "psf/requests",
        "sphinx-doc/sphinx",
        "pylint-dev/pylint",
        "pydata/xarray",
        "mwaskom/seaborn",
    ):
        # For src-layout repos (`src/` exists), add `src` to PYTHONPATH ahead of worktree & pydeps
        if (worktree / "src").is_dir():
            env["PYTHONPATH"] = f"{worktree / 'src'}:{base_pp}"
        node_ids = [t for t in f2p + p2p if "::" in t or t.endswith(".py")]
        if not node_ids:
            node_ids = [p for p in _extract_test_files_from_patch(test_patch) if p.endswith(".py")]
        # Limit P2P bloat only if >150 tests, always include 100% of F2P
        if len(node_ids) > 150:
            node_ids = list(f2p) + [t for t in p2p[:100] if t not in f2p]
        cmd = [python_exe, "-m", "pytest", "-q", "--tb=short", *node_ids]
        cp = _run(cmd, cwd=worktree, env=env, timeout=timeout)
        out = (cp.stdout or "") + "\n" + (cp.stderr or "")
        ok = (cp.returncode == 0) and ("passed" in out) and ("failed" not in out.lower())
        return ok, out[-4000:]

    raise ValueError(f"Unsupported pure-Python repo: {repo}")


def evaluate_patch_on_instance(
    instance: Dict[str, Any],
    model_patch: str,
    python_exe: str = sys.executable,
    cache_dir: Path = REPOS_CACHE,
    timeout: int = 120,
) -> Dict[str, Any]:
    """
    Applies `model_patch` (if non-empty) + official hidden `test_patch` on a pristine checkout
    of `base_commit` and runs official `FAIL_TO_PASS` + `PASS_TO_PASS` tests.
    """
    t0 = time.time()
    repo = instance["repo"]
    base_commit = instance["base_commit"]
    test_patch = instance["test_patch"]
    f2p = json.loads(instance["FAIL_TO_PASS"]) if isinstance(instance["FAIL_TO_PASS"], str) else list(instance["FAIL_TO_PASS"])
    p2p = json.loads(instance["PASS_TO_PASS"]) if isinstance(instance["PASS_TO_PASS"], str) else list(instance["PASS_TO_PASS"])

    with tempfile.TemporaryDirectory(prefix="khalil_swe_eval_", ignore_cleanup_errors=True) as tmp:
        wt = Path(tmp) / "repo"
        checkout_clean_worktree(repo, base_commit, wt, cache_dir=cache_dir)

        if model_patch and model_patch.strip():
            pf = Path(tmp) / "model.patch"
            pf.write_text(model_patch, encoding="utf-8")
            ap = _run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=wt, timeout=30)
            if ap.returncode != 0:
                return {
                    "instance_id": instance["instance_id"],
                    "repo": repo,
                    "resolved": False,
                    "patch_applied": False,
                    "error": f"git apply model_patch failed: {ap.stderr[-600:]}",
                    "elapsed_sec": round(time.time() - t0, 2),
                }

        tf = Path(tmp) / "test.patch"
        tf.write_text(test_patch, encoding="utf-8")
        tp = _run(["git", "apply", "--whitespace=nowarn", str(tf)], cwd=wt, timeout=30)
        if tp.returncode != 0:
            return {
                "instance_id": instance["instance_id"],
                "repo": repo,
                "resolved": False,
                "patch_applied": True,
                "error": f"git apply test_patch failed: {tp.stderr[-600:]}",
                "elapsed_sec": round(time.time() - t0, 2),
            }

        try:
            ok, log = _run_repo_tests(repo, wt, test_patch, f2p, p2p, python_exe=python_exe, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {
                "instance_id": instance["instance_id"],
                "repo": repo,
                "resolved": False,
                "patch_applied": True,
                "error": f"Test execution timed out after {timeout}s",
                "elapsed_sec": round(time.time() - t0, 2),
            }

        return {
            "instance_id": instance["instance_id"],
            "repo": repo,
            "resolved": bool(ok),
            "patch_applied": True,
            "error": "" if ok else log[-1200:],
            "elapsed_sec": round(time.time() - t0, 2),
        }


def curate_gold_verified_suite(
    out_jsonl: Path = CURATED_JSONL,
    target_counts: Optional[Dict[str, int]] = None,
    python_exe: str = sys.executable,
) -> List[Dict[str, Any]]:
    """
    Downloads official `princeton-nlp/SWE-bench_Verified` and curates a diverse, strictly
    two-sided gold-verified pure-Python benchmark suite:
      - `base_commit + test_patch`       MUST FAIL (`resolved == False`)
      - `base_commit + gold + test_patch` MUST PASS (`resolved == True`)
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    if target_counts is None:
        target_counts = {
            "django/django": 14,
            "sympy/sympy": 10,
            "pytest-dev/pytest": 3,
            "pallets/flask": 1,
            "psf/requests": 2,
        }

    p = hf_hub_download("princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(p).to_pylist()

    curated: List[Dict[str, Any]] = []
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    for repo, want in target_counts.items():
        # Sort newest first (best Python 3.11/3.12 compatibility) while mixing difficulties!
        cands = [r for r in rows if r["repo"] == repo]
        cands.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        # Interleave difficulties so we include both `<15 min` AND `15 min - 1 hour` / `1-4 hours`!
        easy = [r for r in cands if r.get("difficulty") == "<15 min fix"]
        med = [r for r in cands if r.get("difficulty") == "15 min - 1 hour"]
        hard = [r for r in cands if r.get("difficulty") not in ("<15 min fix", "15 min - 1 hour")]
        ordered: List[Dict[str, Any]] = []
        for i in range(max(len(easy), len(med), len(hard))):
            if i < len(med):
                ordered.append(med[i])
            if i < len(easy):
                ordered.append(easy[i])
            if i < len(hard):
                ordered.append(hard[i])

        got = 0
        print(f"\n=== Curating {want} gold-verified instances from {repo} ===", flush=True)
        ensure_repo_mirror(repo)
        for inst in ordered:
            if got >= want:
                break
            iid = inst["instance_id"]
            # Check 1: base + test_patch MUST FAIL
            r_base = evaluate_patch_on_instance(inst, "", python_exe=python_exe, timeout=90)
            if r_base["resolved"] or not r_base["patch_applied"]:
                print(f"  [SKIP-BASE] {iid} (resolved={r_base['resolved']} applied={r_base['patch_applied']})", flush=True)
                continue
            # Check 2: base + gold patch + test_patch MUST PASS
            r_gold = evaluate_patch_on_instance(inst, inst["patch"], python_exe=python_exe, timeout=90)
            if not r_gold["resolved"]:
                print(f"  [SKIP-GOLD] {iid} ({r_gold['error'].splitlines()[-1] if r_gold['error'] else 'failed'})", flush=True)
                continue
            got += 1
            curated.append(inst)
            print(
                f"  [VERIFIED {got:2d}/{want}] {iid:30s} | diff={inst.get('difficulty','?'):16s} "
                f"| base=FAIL ({r_base['elapsed_sec']}s) -> gold=PASS ({r_gold['elapsed_sec']}s)",
                flush=True,
            )
            # Incrementally save so progress persists
            with out_jsonl.open("w", encoding="utf-8") as fh:
                for row in curated:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nCURATION COMPLETE: {len(curated)} gold-verified official SWE-bench Verified instances -> {out_jsonl}", flush=True)
    return curated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curate", action="store_true")
    ap.add_argument("--out", default=str(CURATED_JSONL))
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    if args.curate:
        curate_gold_verified_suite(Path(args.out), python_exe=args.python)


if __name__ == "__main__":
    main()
