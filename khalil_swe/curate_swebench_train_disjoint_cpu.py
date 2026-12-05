#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
curate_swebench_train_disjoint_cpu.py
=====================================
Zero-GPU CPU builder for **Strictly Disjoint Real-Repo Training Pool** (`swebench_train_disjoint_84.jsonl`):
  - Excludes 100% of `swebench_verified_100.jsonl` (zero train/eval leakage!).
  - Verifies every candidate two-sidedly on clean base commits (`base+test_patch` FAILS,
    `base+gold+test_patch` PASSES) using parallel CPU workers (`JW-01` *Mā Ṣaḥḥa ʿIndī*).
  - Targets `60` Django + `24` SymPy = `84` real issues prioritizing `<15 min` and `15 min - 1 hour`
    for high-yield Phase 3 `KhalilSWE v3.5` real-repo trajectory harvesting!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

SWE_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = SWE_ROOT.parent
if str(PARENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PARENT_ROOT))

from khalil_swe.curate_swebench_100_cpu import _verify_one
from khalil_swe.swebench_harness import ensure_repo_mirror


def _order_for_high_yield(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Interleave `<15 min fix` and `15 min - 1 hour` first (highest verified rollout yield + rich diversity), newest first
    cands.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
    easy = [r for r in cands if r.get("difficulty") == "<15 min fix"]
    med = [r for r in cands if r.get("difficulty") == "15 min - 1 hour"]
    hard = [r for r in cands if r.get("difficulty") not in ("<15 min fix", "15 min - 1 hour")]
    out: List[Dict[str, Any]] = []
    for i in range(max(len(easy), len(med))):
        if i < len(easy):
            out.append(easy[i])
        if i < len(med):
            out.append(med[i])
    out.extend(hard)
    return out


def main() -> None:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--django-target", type=int, default=60)
    ap.add_argument("--sympy-target", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(SWE_ROOT / "data" / "swebench_train_disjoint_84.jsonl"))
    args = ap.parse_args()

    t0 = time.time()
    eval100_p = SWE_ROOT / "data" / "swebench_verified_100.jsonl"
    eval_ids: Set[str] = {
        json.loads(l)["instance_id"]
        for l in eval100_p.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    print(f"Loaded {len(eval_ids)} locked eval100 IDs (strictly excluded from train pool!).", flush=True)

    out_p = Path(args.out)
    verified: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set(eval_ids)
    if out_p.exists():
        for l in out_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                if obj["instance_id"] not in eval_ids:
                    verified.append(obj)
                    seen_ids.add(obj["instance_id"])
        print(f"Resumed {len(verified)} already-verified disjoint train issues.", flush=True)

    pq_path = hf_hub_download("princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet", repo_type="dataset")
    all_rows = pq.read_table(pq_path).to_pylist()

    quotas = [
        ("sympy/sympy", args.sympy_target),
        ("django/django", args.django_target),
    ]
    py_exe = sys.executable

    for repo, target in quotas:
        already = sum(1 for r in verified if r["repo"] == repo)
        if already >= target:
            print(f"[DONE] {repo}: already {already}/{target}", flush=True)
            continue
        ensure_repo_mirror(repo)
        pool = [r for r in all_rows if r["repo"] == repo and r["instance_id"] not in seen_ids]
        pool = _order_for_high_yield(pool)
        print(f"\n=== Curating DISJOINT train {repo} (have={already}, target={target}, pool={len(pool)}) ===", flush=True)
        got = already
        batch_sz = max(4, args.workers)
        for start_i in range(0, len(pool), batch_sz):
            if got >= target:
                break
            chunk = pool[start_i : start_i + batch_sz]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(chunk))) as ex:
                results = list(ex.map(lambda row: _verify_one(row, py_exe), chunk))
            for r in results:
                if r["ok"] and got < target:
                    inst = dict(r["inst"])
                    assert inst["instance_id"] not in eval_ids, "LEAKAGE GUARD TRIGGERED!"
                    inst["khalil_split"] = "train_disjoint"
                    verified.append(inst)
                    seen_ids.add(inst["instance_id"])
                    got += 1
                    print(
                        f"  [TRAIN-VERIFIED {got:2d}/{target} | tot={len(verified):2d}] "
                        f"{inst['instance_id']:28s} | {inst.get('difficulty','?'):15s} "
                        f"| base=FAIL({r['base_s']}s) -> gold=PASS({r['gold_s']}s)",
                        flush=True,
                    )
                elif not r["ok"]:
                    print(f"  [SKIP] {r['id']:28s} | {r['why']}", flush=True)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as fh:
                for row in verified:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Final hard disjointness assertion!
    train_ids = {r["instance_id"] for r in verified}
    overlap = train_ids & eval_ids
    assert not overlap, f"CRITICAL: train/eval overlap detected: {overlap}"

    summary = {
        "total_verified_train_disjoint": len(verified),
        "overlap_with_eval100": len(overlap),
        "by_repo": dict(Counter(r["repo"] for r in verified)),
        "by_difficulty": dict(Counter(r.get("difficulty", "?") for r in verified)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sum_p = out_p.with_name("swebench_train_disjoint_summary.json")
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
