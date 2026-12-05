#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
curate_swebench_100_cpu.py
==========================
Zero-GPU CPU builder for **Official Gold-Verified `SWE-bench Verified 100`** across multiple
pure-Python repositories (`django/django`, `sympy/sympy`, `pytest-dev/pytest`, `psf/requests`,
`pallets/flask`, `sphinx-doc/sphinx`).

Preserves the exact existing 34-issue split (`24` Dev + `10` Held-Out) and adds 66 brand-new,
strictly two-sidedly verified (`base+test_patch` FAILS, `base+gold+test_patch` PASSES) issues!
"""

from __future__ import annotations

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

from khalil_swe.swebench_harness import ensure_repo_mirror, evaluate_patch_on_instance


def _verify_one(inst: Dict[str, Any], python_exe: str) -> Dict[str, Any]:
    iid = inst["instance_id"]
    r_base = evaluate_patch_on_instance(inst, "", python_exe=python_exe, timeout=75)
    if r_base["resolved"] or not r_base["patch_applied"]:
        return {"ok": False, "id": iid, "why": f"base_fail_chk(res={r_base['resolved']},app={r_base['patch_applied']})"}
    r_gold = evaluate_patch_on_instance(inst, inst["patch"], python_exe=python_exe, timeout=75)
    if not r_gold["resolved"]:
        err_tail = r_gold["error"].splitlines()[-1][:100] if r_gold.get("error") else "failed"
        return {"ok": False, "id": iid, "why": f"gold_fail({err_tail})"}
    return {
        "ok": True,
        "id": iid,
        "inst": inst,
        "base_s": r_base["elapsed_sec"],
        "gold_s": r_gold["elapsed_sec"],
    }


def _interleave_by_difficulty(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cands.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
    med = [r for r in cands if r.get("difficulty") == "15 min - 1 hour"]
    easy = [r for r in cands if r.get("difficulty") == "<15 min fix"]
    hard = [r for r in cands if r.get("difficulty") not in ("<15 min fix", "15 min - 1 hour")]
    out: List[Dict[str, Any]] = []
    for i in range(max(len(med), len(easy), len(hard))):
        if i < len(med):
            out.append(med[i])
        if i < len(easy):
            out.append(easy[i])
        if i < len(hard):
            out.append(hard[i])
    return out


def main() -> None:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    t0 = time.time()
    dev24_p = SWE_ROOT / "data" / "swebench_verified_purepy_30.jsonl"
    ho10_p = SWE_ROOT / "data" / "swebench_verified_heldout_12.jsonl"
    out_100 = SWE_ROOT / "data" / "swebench_verified_100.jsonl"
    out_ho76 = SWE_ROOT / "data" / "swebench_verified_heldout_76.jsonl"

    curated: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for p, split_lbl in ((dev24_p, "dev24"), (ho10_p, "heldout10")):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    obj = json.loads(ln)
                    obj["khalil_split"] = split_lbl
                    curated.append(obj)
                    seen_ids.add(obj["instance_id"])

    print(f"Loaded {len(curated)} existing verified issues ({Counter(r['repo'] for r in curated)})", flush=True)
    need_total = 100 - len(curated)
    if need_total <= 0:
        print("Already have >=100 verified issues!")
        return

    pq_path = hf_hub_download("princeton-nlp/SWE-bench_Verified", "data/test-00000-of-00001.parquet", repo_type="dataset")
    all_rows = pq.read_table(pq_path).to_pylist()

    # Repo quotas for the 66 new held-out issues (diverse multi-repo first, then fill with SymPy + Django!)
    repo_quotas = [
        ("pallets/flask", 1, 2),
        ("psf/requests", 6, 8),
        ("pytest-dev/pytest", 10, 19),
        ("sphinx-doc/sphinx", 8, 18),
        ("sympy/sympy", 20, 42),
        ("django/django", 66, 90),  # fills remaining slots to reach exact 100!
    ]

    py_exe = sys.executable
    added: List[Dict[str, Any]] = []

    for repo, want_repo, max_probe in repo_quotas:
        remaining_global = 100 - (len(curated) + len(added))
        if remaining_global <= 0:
            break
        target = min(want_repo, remaining_global)
        pool = [r for r in all_rows if r["repo"] == repo and r["instance_id"] not in seen_ids]
        pool = _interleave_by_difficulty(pool)[:max_probe]
        if not pool:
            continue
        print(f"\n=== Probing {repo} (want={target}, pool={len(pool)}) ===", flush=True)
        try:
            ensure_repo_mirror(repo)
        except Exception as e:
            print(f"  [SKIP-REPO] {repo} clone error: {e}", flush=True)
            continue

        got_repo = 0
        # Process in batches of 6 in parallel so we stop as soon as we hit `target`!
        batch_sz = 6
        for start_i in range(0, len(pool), batch_sz):
            if got_repo >= target:
                break
            chunk = pool[start_i : start_i + batch_sz]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(chunk))) as ex:
                results = list(ex.map(lambda row: _verify_one(row, py_exe), chunk))
            for r in results:
                if r["ok"] and got_repo < target:
                    inst = dict(r["inst"])
                    inst["khalil_split"] = "heldout_expand66"
                    added.append(inst)
                    seen_ids.add(inst["instance_id"])
                    got_repo += 1
                    print(
                        f"  [VERIFIED {got_repo:2d}/{target} | total={len(curated)+len(added):3d}/100] "
                        f"{inst['instance_id']:30s} | diff={inst.get('difficulty','?'):15s} "
                        f"| base=FAIL({r['base_s']}s) -> gold=PASS({r['gold_s']}s)",
                        flush=True,
                    )
                elif not r["ok"]:
                    print(f"  [SKIP] {r['id']:30s} | {r['why']}", flush=True)

            # Incremental persist after every batch
            combined = curated + added
            with out_100.open("w", encoding="utf-8") as fh:
                for row in combined:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    combined = curated + added
    with out_100.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    ho_only = [r for r in combined if r.get("khalil_split") != "dev24"]
    with out_ho76.open("w", encoding="utf-8") as fh:
        for row in ho_only:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_verified": len(combined),
        "by_repo": dict(Counter(r["repo"] for r in combined)),
        "by_split": dict(Counter(r.get("khalil_split", "?") for r in combined)),
        "by_difficulty": dict(Counter(r.get("difficulty", "?") for r in combined)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (SWE_ROOT / "data" / "swebench_verified_100_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SWE-BENCH VERIFIED 100 CURATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
