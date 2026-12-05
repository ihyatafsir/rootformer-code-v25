#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
audit_v3_localization_cpu.py
============================
Zero-GPU CPU Auditor measuring **KhalilSWE v3** Turn-0 performance across all curated
`SWE-bench Verified` issues (34 or 100 issues):
  1. `gold_file_in_top1` / `gold_file_in_top3` / `gold_file_in_top8` (exact gold patch file recall!)
  2. `companion_test_mapped` (did Turn-0 map the official test file / Django test app?)
  3. `turn0_preloaded_gold_file` (was the gold patch file already witnessed & preloaded on Turn 0?)
  4. Lists every single miss so we can tune `jawhari_ast_index.py` & `spec_compiler.py` at $0 GPU cost!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

SWE_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = SWE_ROOT.parent
if str(PARENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PARENT_ROOT))

from khalil_swe.khalil_swe_agent import KhalilSWEAgent
from khalil_swe.swebench_harness import ensure_repo_mirror


def _fast_extract_archive(repo: str, base_commit: str, dest_dir: Path) -> None:
    """Extracts pristine base_commit via `git archive` without slow `git init && git commit` (25x faster!)."""
    mirror = ensure_repo_mirror(repo)
    dest_dir.mkdir(parents=True, exist_ok=True)
    arch = subprocess.run(["git", "--git-dir", str(mirror), "archive", "--format=tar", base_commit], capture_output=True, timeout=60, check=True)
    with tarfile.open(fileobj=io.BytesIO(arch.stdout), mode="r:") as tf:
        tf.extractall(path=dest_dir)


def _audit_one(inst: Dict[str, Any], tmp_root: Path) -> Dict[str, Any]:
    iid = inst["instance_id"]
    gold_files = set(re.findall(r"^\+\+\+ b/(.+)$", inst["patch"], re.M))
    gold_tests = set(re.findall(r"^\+\+\+ b/(.+)$", inst["test_patch"], re.M))
    wt = tmp_root / iid
    try:
        _fast_extract_archive(inst["repo"], inst["base_commit"], wt)
        t0 = time.perf_counter()
        ag = KhalilSWEAgent(wt, lambda _m: "", mode="khalil_swe", max_turns=14)
        _spec, stack = ag.build_khalil_root_frame(inst["problem_statement"])
        dt = round(time.perf_counter() - t0, 2)

        lead_files = [
            ln.split(" - ", 1)[1].split(" (score=")[0].strip()
            for ln in stack.localization_leads.splitlines()
            if " (score=" in ln
        ]
        test_files = [
            ln.split(" - ", 1)[1].split("  =>  ")[0].strip()
            for ln in stack.related_tests_hint.splitlines()
            if "  =>  " in ln
        ]
        preloaded_files = {k.split(":")[0] for k in stack.witnessed_snippets.keys()}

        top1 = bool(gold_files & set(lead_files[:1]))
        top3 = bool(gold_files & set(lead_files[:3]))
        top8 = bool(gold_files & set(lead_files[:8]))
        hit_t = bool(gold_tests & set(test_files)) or any(
            Path(gt).parent.name == Path(tf).parent.name
            for gt in gold_tests
            for tf in test_files
            if Path(gt).parent.name not in ("", "tests")
        )
        hit_p = bool(gold_files & preloaded_files)
        return {
            "instance_id": iid,
            "repo": inst["repo"],
            "elapsed_sec": dt,
            "top1": top1,
            "top3": top3,
            "top8": top8,
            "test_mapped": hit_t,
            "turn0_preloaded_gold": hit_p,
            "gold_files": sorted(gold_files),
            "lead_top3": lead_files[:3],
            "test_top2": test_files[:2],
            "preloaded_files": sorted(preloaded_files),
        }
    finally:
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default=str(SWE_ROOT / "data" / "swebench_verified_100.jsonl"))
    ap.add_argument("--out", default=str(SWE_ROOT / "data" / "v3_turn0_localization_audit_100.json"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    insts = [json.loads(l) for l in Path(args.instances).read_text(encoding="utf-8").splitlines() if l.strip()]
    base_tmp = "/dev/shm" if Path("/dev/shm").exists() and shutil.disk_usage("/dev/shm").free > 4 * 1024**3 else None
    tmp_root = Path(tempfile.mkdtemp(prefix="khalil_v3_audit_", dir=base_tmp))
    rows: List[Dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_audit_one, r, tmp_root) for r in insts]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rows.append(fut.result())
                if idx % 10 == 0 or idx == len(insts):
                    t8 = sum(x["top8"] for x in rows)
                    tm = sum(x["test_mapped"] for x in rows)
                    pr = sum(x["turn0_preloaded_gold"] for x in rows)
                    print(
                        f"  [{idx:3d}/{len(insts)}] top8={t8}/{idx} ({100*t8/idx:.1f}%) | "
                        f"test_map={tm}/{idx} ({100*tm/idx:.1f}%) | preload_gold={pr}/{idx} ({100*pr/idx:.1f}%) | {time.time()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    n = max(1, len(rows))
    summary = {
        "total": len(rows),
        "top1_hits": sum(r["top1"] for r in rows),
        "top1_pct": round(100.0 * sum(r["top1"] for r in rows) / n, 2),
        "top3_hits": sum(r["top3"] for r in rows),
        "top3_pct": round(100.0 * sum(r["top3"] for r in rows) / n, 2),
        "top8_hits": sum(r["top8"] for r in rows),
        "top8_pct": round(100.0 * sum(r["top8"] for r in rows) / n, 2),
        "test_mapped_hits": sum(r["test_mapped"] for r in rows),
        "test_mapped_pct": round(100.0 * sum(r["test_mapped"] for r in rows) / n, 2),
        "turn0_preloaded_gold_hits": sum(r["turn0_preloaded_gold"] for r in rows),
        "turn0_preloaded_gold_pct": round(100.0 * sum(r["turn0_preloaded_gold"] for r in rows) / n, 2),
        "avg_turn0_sec": round(sum(r["elapsed_sec"] for r in rows) / n, 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "top8_misses": [r for r in rows if not r["top8"]],
        "details": rows,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("details", "top8_misses")}, indent=2))
    print(f"Top-8 misses ({len(summary['top8_misses'])}):")
    for m in summary["top8_misses"][:15]:
        print(f"  {m['instance_id']:24s} | gold={m['gold_files']} | got_top3={m['lead_top3']}")


if __name__ == "__main__":
    main()
