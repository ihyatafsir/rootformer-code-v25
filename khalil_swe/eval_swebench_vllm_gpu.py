#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
eval_swebench_vllm_gpu.py
=========================
High-throughput **Batched Lockstep `vLLM` FP8/BF16** evaluator for real unmodified
`princeton-nlp/SWE-bench_Verified` pure-Python repositories (`KhalilSWE v2`).

Upgrades in `KhalilSWE v2`:
  1. Accepts an optional pre-loaded `(llm, tok)` so multi-suite GPU runs load 27B weights ONCE.
  2. Fixes `reasoning_effort="medium"` in `_format_chat` (preventing default `xhigh` truncation).
  3. Supports 3 clean thinking modes:
       - `fast` (`enable_thinking=False`)
       - `--native-nwp` (`enable_thinking=True, reasoning_effort="medium"`, single-pass natural `</think>`)
       - `--qata` (Two-Phase *Qaṭʿ al-Waswasa* at `medium` effort, preserving concise thought in history)
  4. Uses `KhalilSWEAgent.execute_single_turn_tool` so `read_file` pins verbatim code into the `AK-05`
     witnessed-code cache, `run_tests` updates `ZH-01` *Lawlā/Law*, and `git_diff`/`revert_file` work.
  5. Wires **`ZH-02` Polarity Arbiter + `GH-06` Multi-Candidate Arbitration** (`--num-candidates 2`)!
  6. Persists turn-by-turn traces + `task_results: {instance_id: bool}` for exact paired McNemar tests.
"""

from __future__ import annotations

import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

import argparse
import concurrent.futures
import gc
import json
import shutil
import sys
import tempfile
import time
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

SWE_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = SWE_ROOT.parent
if str(PARENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PARENT_ROOT))

from khalil_swe.khalil_swe_agent import (
    KHALIL_SYSTEM_PROMPT,
    REACT_BASELINE_SYSTEM_PROMPT,
    KhalilSWEAgent,
    parse_tool_calls,
)
from khalil_swe.mubarrad_context import ProtectedFrameStack
from khalil_swe.polarity_arbiter import (
    CandidatePatch,
    arbitrate_candidates_gh06,
    build_rz02_differential_probe_prompt,
    build_zh02_polarity_audit_prompt,
    execute_rz02_differential_probe_on_repo,
    parse_zh02_verdicts,
)
from khalil_swe.spec_compiler import compile_issue_spec
from khalil_swe.swebench_harness import (
    CURATED_JSONL,
    REPOS_CACHE,
    checkout_clean_worktree,
    ensure_repo_mirror,
    evaluate_patch_on_instance,
)


def _is_qwen4_tokenizer(tok: Any) -> bool:
    """
    Detects Qwen4 tokenizers (`encoding_qwen4.py`) which require `tokenize=True` (token-ID-level
    control tokens like `<think>`=248068 / `</think>`=248069) and validate `reasoning_effort`
    strictly against `("xhigh", "high", "low", "off")`.
    """
    cls_name = type(tok).__name__.lower()
    name_or_path = str(getattr(tok, "name_or_path", "")).lower()
    if "qwen4" in cls_name or "qwen4" in name_or_path:
        return True
    if hasattr(tok, "encoding") and hasattr(getattr(tok, "encoding", None), "render_tokens"):
        return True
    if getattr(tok, "chat_template", "__UNSET__") is None and hasattr(tok, "apply_chat_template"):
        return True
    return False


def _normalize_reasoning_effort_for_tok(tok: Any, reasoning_effort: str = "medium") -> str:
    eff = (reasoning_effort or "medium").strip().lower()
    if _is_qwen4_tokenizer(tok):
        if eff in ("medium", "auto", ""):
            return "high"
        if eff not in ("xhigh", "high", "low", "off"):
            return "high"
    return eff


def _get_think_close_token_id(tok: Any) -> Optional[int]:
    """Resolves exact `</think>` control token ID (e.g. `248069` on Qwen4) if present in vocab."""
    try:
        tid = tok.convert_tokens_to_ids("</think>")
        if isinstance(tid, int) and tid >= 0:
            unk = getattr(tok, "unk_token_id", None)
            if unk is None or tid != unk:
                return tid
    except Exception:
        pass
    return None


def _extract_id_list(encoded: Any) -> List[int]:
    """Normalizes `apply_chat_template(..., tokenize=True)` return values (list / dict / BatchEncoding / Tensor)."""
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        if "input_ids" in encoded:
            encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def _format_chat(
    tok: Any,
    messages: List[Dict[str, str]],
    enable_thinking: bool = False,
    reasoning_effort: str = "medium",
) -> str:
    eff = _normalize_reasoning_effort_for_tok(tok, reasoning_effort)
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking:
        try:
            return tok.apply_chat_template(
                messages, enable_thinking=True, reasoning_effort=eff, **kwargs
            )
        except (TypeError, ValueError):
            pass
    try:
        return tok.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except (TypeError, ValueError):
        return tok.apply_chat_template(messages, **kwargs)


def _format_chat_ids(
    tok: Any,
    messages: List[Dict[str, str]],
    enable_thinking: bool = False,
    reasoning_effort: str = "medium",
    preserve_thinking: bool = False,
) -> List[int]:
    """
    Token-ID-exact chat formatter required by Qwen4 (`tokenize=True`) and safe across Qwen3.8/3.5.
    Guarantees `<think>` / `</think>` control token IDs are emitted at the protocol level!
    """
    eff = _normalize_reasoning_effort_for_tok(tok, reasoning_effort)
    if _is_qwen4_tokenizer(tok):
        eff_arg = eff if enable_thinking else "off"
        for call_kwargs in (
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
                "reasoning_effort": eff_arg,
                "preserve_thinking": preserve_thinking,
            },
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "reasoning_effort": eff_arg,
                "preserve_thinking": preserve_thinking,
            },
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
            },
            {"tokenize": True, "add_generation_prompt": True},
        ):
            try:
                return _extract_id_list(tok.apply_chat_template(messages, **call_kwargs))
            except (TypeError, ValueError):
                continue
    return list(tok.encode(_format_chat(tok, messages, enable_thinking=enable_thinking, reasoning_effort=eff)))


def _prompt_token_len(
    tok: Any,
    messages: List[Dict[str, str]],
    enable_thinking: bool = False,
    reasoning_effort: str = "medium",
) -> int:
    return len(_format_chat_ids(tok, messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort))


def _make_vllm_prompt(
    tok: Any,
    messages: List[Dict[str, str]],
    enable_thinking: bool = False,
    reasoning_effort: str = "medium",
) -> Any:
    if _is_qwen4_tokenizer(tok):
        return {"prompt_token_ids": _format_chat_ids(tok, messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)}
    return _format_chat(tok, messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)


def _decode_qwen4_output(tok: Any, output_obj: Any, think_close_id: Optional[int]) -> Tuple[str, bool, List[int], str]:
    """
    Decodes a vLLM CompletionOutput on Qwen4 at the token-ID level so `</think>` (token 248069) is
    NEVER lost even when vLLM strips special tokens (`skip_special_tokens=True`)!
    Returns `(full_reply_text, closed_naturally, thought_token_ids, clean_thought_tail)`.
    """
    out_ids = list(getattr(output_obj, "token_ids", []) or [])
    raw_txt = str(getattr(output_obj, "text", "") or "")
    if think_close_id is not None and think_close_id in out_ids:
        pos = out_ids.index(think_close_id)
        thought_ids = out_ids[:pos]
        post_ids = out_ids[pos + 1 :]
        thought_txt = tok.decode(thought_ids, skip_special_tokens=True).strip()
        post_txt = tok.decode(post_ids, skip_special_tokens=True).strip()
        full_reply = f"<think>\n{thought_txt[-500:]}\n</think>\n{post_txt}" if thought_txt else post_txt
        return full_reply, True, thought_ids, thought_txt[-500:]
    if "</think>" in raw_txt:
        th_part, post_part = raw_txt.rsplit("</think>", 1)
        th_clean = th_part.replace("<think>", "").strip()
        full_reply = f"<think>\n{th_clean[-500:]}\n</think>\n{post_part.strip()}" if th_clean else post_part.strip()
        return full_reply, True, out_ids, th_clean[-500:]
    th_clean = raw_txt.replace("<think>", "").strip()
    return raw_txt, False, out_ids, th_clean[-500:]


def _batched_generate(
    llm: Any,
    tok: Any,
    batch_messages: List[List[Dict[str, str]]],
    use_qata: bool,
    native_nwp: bool,
    qata_think_budget: int,
    max_reply_tokens: int,
    temperature: float,
    seed: int = 2026,
    reasoning_effort: str = "medium",
) -> Tuple[List[str], List[bool]]:
    """
    Returns `(replies, closed_naturally_flags)` across the active batch.
    Supports BOTH Qwen3.8/3.5 string prompts AND Qwen4 token-ID (`TokensPrompt`) control-token encoding!
    """
    from vllm import SamplingParams

    is_q4 = _is_qwen4_tokenizer(tok)
    eff = _normalize_reasoning_effort_for_tok(tok, reasoning_effort)
    think_close_id = _get_think_close_token_id(tok) if is_q4 else None

    if not use_qata and not native_nwp:
        prompts = [_make_vllm_prompt(tok, m, enable_thinking=False, reasoning_effort=eff) for m in batch_messages]
        sp = SamplingParams(
            temperature=temperature,
            top_p=0.95 if temperature > 0 else 1.0,
            top_k=20 if temperature > 0 else -1,
            max_tokens=max_reply_tokens,
            seed=seed,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs], [True] * len(outs)

    if native_nwp:
        t_use = temperature if temperature > 0 else (0.6 if is_q4 else 0.2)
        if is_q4:
            p_ids_list = [_format_chat_ids(tok, m, enable_thinking=True, reasoning_effort=eff) for m in batch_messages]
            prompts = [{"prompt_token_ids": ids} for ids in p_ids_list]
        else:
            p_ids_list = []
            prompts = [_format_chat(tok, m, enable_thinking=True, reasoning_effort=eff) for m in batch_messages]
        sp = SamplingParams(
            temperature=t_use,
            top_p=0.95,
            top_k=20,
            max_tokens=max_reply_tokens + qata_think_budget,
            seed=seed,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        replies: List[str] = []
        closed_flags: List[bool] = []
        rescue_indices: List[int] = []
        rescue_prompts: List[Any] = []
        rescue_thoughts: List[str] = []
        for i, o in enumerate(outs):
            if is_q4:
                full_r, closed, th_ids, th_tail = _decode_qwen4_output(tok, o.outputs[0], think_close_id)
                closed_flags.append(closed)
                if closed and bool(parse_tool_calls(full_r)):
                    replies.append(full_r)
                else:
                    replies.append("")
                    trimmed_th = th_ids[-1400:]
                    close_seq = [think_close_id] if think_close_id is not None else tok.encode("\n</think>\n", add_special_tokens=False)
                    rescue_prompts.append({"prompt_token_ids": p_ids_list[i] + trimmed_th + close_seq})
                    rescue_indices.append(i)
                    rescue_thoughts.append(th_tail)
            else:
                txt = o.outputs[0].text
                closed = "</think>" in txt
                closed_flags.append(closed)
                if closed and bool(parse_tool_calls(txt)):
                    replies.append(txt)
                else:
                    replies.append("")
                    clean_t = txt.rsplit("</think>", 1)[0].strip()[-1400:]
                    rescue_prompts.append(prompts[i] + clean_t + "\n</think>\n")
                    rescue_indices.append(i)
                    rescue_thoughts.append(clean_t[-500:])
        if rescue_prompts:
            sp_r = SamplingParams(temperature=0.0, max_tokens=max_reply_tokens, seed=seed)
            outs_r = llm.generate(rescue_prompts, sp_r, use_tqdm=False)
            for idx, th_tail, o_r in zip(rescue_indices, rescue_thoughts, outs_r):
                act_txt = o_r.outputs[0].text
                replies[idx] = f"<think>\n{th_tail}\n</think>\n{act_txt}" if (is_q4 and th_tail) else act_txt
        return replies, closed_flags

    # Two-Phase Qaṭʿ al-Waswasa (`reasoning_effort` auto-mapped: `medium` on Qwen3.8, `high` on Qwen4)
    if is_q4:
        p1_ids_list = [_format_chat_ids(tok, m, enable_thinking=True, reasoning_effort=eff) for m in batch_messages]
        p1_prompts: List[Any] = [{"prompt_token_ids": ids} for ids in p1_ids_list]
    else:
        p1_ids_list = []
        p1_prompts = [_format_chat(tok, m, enable_thinking=True, reasoning_effort=eff) for m in batch_messages]
    t1 = max(0.3, temperature) if temperature > 0 else (0.6 if is_q4 else 0.3)
    sp1_kwargs: Dict[str, Any] = {
        "temperature": t1,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": qata_think_budget,
        "stop": ["</think>"],
        "include_stop_str_in_output": True,
        "seed": seed,
    }
    if think_close_id is not None:
        sp1_kwargs["stop_token_ids"] = [think_close_id]
    sp1 = SamplingParams(**sp1_kwargs)
    outs1 = llm.generate(p1_prompts, sp1, use_tqdm=False)

    final_replies: List[str] = [""] * len(batch_messages)
    closed_flags = [False] * len(batch_messages)
    p2_indices: List[int] = []
    p2_prompts: List[Any] = []
    p2_thoughts: List[str] = []

    for i, o1 in enumerate(outs1):
        if is_q4:
            full_r, closed, th_ids, th_tail = _decode_qwen4_output(tok, o1.outputs[0], think_close_id)
            closed_flags[i] = closed
            if closed and bool(parse_tool_calls(full_r)):
                final_replies[i] = full_r
                continue
            close_seq = [think_close_id] if think_close_id is not None else tok.encode("\n</think>\n", add_special_tokens=False)
            p2_prompts.append({"prompt_token_ids": p1_ids_list[i] + th_ids + close_seq})
            p2_indices.append(i)
            p2_thoughts.append(th_tail)
        else:
            txt1 = o1.outputs[0].text
            closed = "</think>" in txt1
            closed_flags[i] = closed
            if closed and bool(parse_tool_calls(txt1)):
                final_replies[i] = txt1
                continue
            clean_thought = txt1.rsplit("</think>", 1)[0].strip()
            p2_prompts.append(p1_prompts[i] + clean_thought + "\n</think>\n")
            p2_indices.append(i)
            p2_thoughts.append(clean_thought[-500:])

    if p2_prompts:
        sp2 = SamplingParams(
            temperature=temperature if temperature > 0 else 0.0,
            top_p=0.95 if temperature > 0 else 1.0,
            max_tokens=max_reply_tokens,
            seed=seed,
        )
        outs2 = llm.generate(p2_prompts, sp2, use_tqdm=False)
        for idx, th_tail, o2 in zip(p2_indices, p2_thoughts, outs2):
            act_txt = o2.outputs[0].text
            final_replies[idx] = f"<think>\n{th_tail}\n</think>\n{act_txt}" if th_tail else act_txt

    return final_replies, closed_flags


def _detect_model_loading_profile(model_path: str) -> Dict[str, Any]:
    """
    Inspects local `config.json` or HF `AutoConfig` (authoritative ground truth when present;
    falls back to basename/repo-ID heuristic only if config is unreachable) to detect:
      - `is_prequantized`: model already carries `quantization_config` (e.g. `Qwen/Qwen4-35B-A3B-FP8`)
      - `is_qwen4`: `qwen4` / `qwen4_moe` architecture (defaults `max_model_len=32768`)
    """
    cfg_dict: Dict[str, Any] = {}
    local_cfg = Path(model_path) / "config.json"
    if local_cfg.is_file():
        try:
            cfg_dict = json.loads(local_cfg.read_text(encoding="utf-8"))
        except Exception:
            cfg_dict = {}
    else:
        try:
            from transformers import AutoConfig

            cfg_obj = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            cfg_dict = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else {}
        except Exception:
            cfg_dict = {}
    if cfg_dict:
        is_prequant = bool(cfg_dict.get("quantization_config"))
        mtype = str(cfg_dict.get("model_type", "")).lower()
        archs = " ".join(str(a).lower() for a in (cfg_dict.get("architectures") or []))
        is_qwen4 = ("qwen4" in mtype) or ("qwen4" in archs)
    else:
        base_low = Path(model_path).name.lower() if model_path else ""
        is_prequant = any(tag in base_low for tag in ("-fp8", "_fp8", "awq", "gptq", "nvfp4"))
        is_qwen4 = "qwen4" in base_low
    return {
        "is_prequantized": is_prequant,
        "is_qwen4": is_qwen4,
        "default_max_model_len": 32768 if is_qwen4 else 16384,
    }


def load_swe_vllm_engine(model_path: str, max_model_len: int = 0) -> Tuple[Any, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prof = _detect_model_loading_profile(model_path)
    eff_max_len = int(max_model_len) if max_model_len and max_model_len > 0 else int(prof["default_max_model_len"])

    extra_vllm: Dict[str, Any] = {}
    try:
        if torch.cuda.get_device_capability(0)[0] >= 9:
            from vllm.engine.arg_utils import EngineArgs as _EngineArgs
            if "gdn_prefill_backend" in {f.name for f in dc_fields(_EngineArgs)}:
                extra_vllm["gdn_prefill_backend"] = "triton"
    except Exception:
        pass

    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    use_online_fp8 = ((cc_major > 8) or (cc_major == 8 and cc_minor >= 9)) and not prof["is_prequantized"]
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    llm_kwargs: Dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "language_model_only": True,
        "max_model_len": eff_max_len,
        "max_num_seqs": 64 if vram_gb >= 64.0 else 32,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": True,
        **extra_vllm,
    }
    if use_online_fp8:
        llm_kwargs["quantization"] = "fp8"
    llm = LLM(**llm_kwargs)
    return llm, tok


def _run_candidate_pass(
    llm: Any,
    tok: Any,
    instances: List[Dict[str, Any]],
    mode: str,
    max_turns: int,
    use_qata: bool,
    native_nwp: bool,
    qata_think_budget: int,
    temperature: float,
    seed: int,
    cache_dir: Path,
    python_exe: str,
    max_model_len: int = 16384,
    max_reply_tokens: int = 1536,
    reasoning_effort: str = "medium",
) -> List[Dict[str, Any]]:
    tmp_root = Path(tempfile.mkdtemp(prefix="khalil_swe_cand_"))
    sessions: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        # Pre-warm bare git mirrors once sequentially so parallel worktree checkouts never race on git clone
        for repo in sorted({inst["repo"] for inst in instances}):
            ensure_repo_mirror(repo, cache_dir=cache_dir)

        def _init_session(inst: Dict[str, Any]) -> Dict[str, Any]:
            iid = inst["instance_id"]
            wt = tmp_root / iid
            checkout_clean_worktree(inst["repo"], inst["base_commit"], wt, cache_dir=cache_dir)
            agent = KhalilSWEAgent(wt, lambda _m: "", mode=mode, python_exe=python_exe, max_turns=max_turns)
            ps = inst["problem_statement"]
            if mode == "khalil_swe":
                spec, stack = agent.build_khalil_root_frame(ps)
                plain_msgs: List[Dict[str, str]] = []
            else:
                spec = compile_issue_spec(ps)
                stack = None
                plain_msgs = [
                    {"role": "system", "content": REACT_BASELINE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Fix the following GitHub issue in this repository:\n\n{ps}"},
                ]
            return {
                "instance": inst,
                "spec": spec,
                "worktree": wt,
                "agent": agent,
                "stack": stack,
                "plain_msgs": plain_msgs,
                "done": False,
                "turns": 0,
                "natural_think_closes": 0,
                "counters": {
                    "tawaqquf_blocks": 0,
                    "js05_blocks": 0,
                    "jk03_rollbacks": 0,
                    "cycle_blocks": 0,
                    "sadd_blocks": 0,
                    "sophism_blocks": 0,
                    "causal_warnings": 0,
                    "repo_tests_ran": False,
                    "repo_tests_passed": False,
                },
                "trace": [],
                "traj_turns": [],
            }

        init_workers = min(10, max(1, len(instances)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=init_workers) as ex_init:
            sessions = list(ex_init.map(_init_session, instances))
        print(f"  [Turn-0 Prep] Checked out + localized {len(sessions)} repos in parallel ({time.time()-t0:.1f}s)", flush=True)

        max_reply_tok = int(max_reply_tokens)
        prompt_tok_cap = int(max_model_len) - (qata_think_budget if (use_qata or native_nwp) else 0) - max_reply_tok - 512

        for turn in range(1, max_turns + 1):
            active = [s for s in sessions if not s["done"]]
            if not active:
                break
            batch_msgs = []
            for s in active:
                if mode == "khalil_swe" and s["stack"] is not None:
                    s["stack"].current_turn = turn
                    s["stack"].active_patch_files = s["agent"].debugger.active_modified_files()
                    s["agent"]._refresh_v4_frame(s["stack"], s["counters"])
                    msgs_i = s["stack"].render_messages()
                    # v4.5.0 dynamic context-length safety guard (16K on Qwen3.8, 32K on Qwen4 — never crashes vLLM!)
                    while _prompt_token_len(tok, msgs_i, enable_thinking=use_qata or native_nwp, reasoning_effort=reasoning_effort) > prompt_tok_cap:
                        if s["stack"].max_verbatim_recent_turns > 2:
                            s["stack"].max_verbatim_recent_turns -= 1
                        elif len(s["stack"].witnessed_snippets) > 2:
                            s["stack"].witnessed_snippets.popitem(last=False)
                        elif s["stack"].max_pinned_chars > 4000:
                            s["stack"].max_pinned_chars = max(4000, s["stack"].max_pinned_chars - 2000)
                        else:
                            break
                        msgs_i = s["stack"].render_messages()
                    batch_msgs.append(msgs_i)
                else:
                    msgs_i = list(s["plain_msgs"])
                    while len(msgs_i) > 4 and _prompt_token_len(tok, msgs_i, enable_thinking=use_qata or native_nwp, reasoning_effort=reasoning_effort) > prompt_tok_cap:
                        del msgs_i[2:4]
                    batch_msgs.append(msgs_i)

            replies, closed_flags = _batched_generate(
                llm,
                tok,
                batch_msgs,
                use_qata=use_qata,
                native_nwp=native_nwp,
                qata_think_budget=qata_think_budget,
                max_reply_tokens=max_reply_tok,
                temperature=temperature,
                seed=seed + turn,
                reasoning_effort=reasoning_effort,
            )

            def _exec_one_turn(item: Tuple[Dict[str, Any], List[Dict[str, str]], str, bool]) -> int:
                s, req_msgs, raw_reply, closed_nat = item
                s["turns"] = turn
                if closed_nat:
                    s["natural_think_closes"] += 1
                ag: KhalilSWEAgent = s["agent"]
                prev_edits = len(ag.debugger.active_modified_files())
                prev_repro_pass = ag.debugger.repro_now_passing
                calls = parse_tool_calls(raw_reply)
                if not calls:
                    obs = "FORMAT ERROR: Emit a valid JSON tool call (or array of up to 3 read-only calls) inside ```tool ... ``` fences."
                    s["trace"].append({"turn": turn, "tool": "PARSE_ERROR", "closed": closed_nat})
                    s["traj_turns"].append(
                        {
                            "turn": turn,
                            "messages": req_msgs,
                            "assistant": raw_reply,
                            "tools": ["PARSE_ERROR"],
                            "obs_head": obs[:140],
                            "is_decisive": False,
                            "closed_nat": closed_nat,
                        }
                    )
                else:
                    fin, exec_names, obs = ag.execute_turn_tools(calls, s["stack"], s["counters"])
                    cur_edits = len(ag.debugger.active_modified_files())
                    cur_repro_pass = ag.debugger.repro_now_passing
                    is_decisive = (
                        fin
                        or ("apply_edit" in exec_names and cur_edits >= max(1, prev_edits))
                        or ("read_symbol" in exec_names)
                        or ("find_callers" in exec_names)
                        or (cur_repro_pass and not prev_repro_pass)
                        or ("run_tests" in exec_names and s["counters"]["repo_tests_passed"] and cur_edits > 0)
                    )
                    s["traj_turns"].append(
                        {
                            "turn": turn,
                            "messages": req_msgs,
                            "assistant": raw_reply,
                            "tools": exec_names,
                            "obs_head": obs.splitlines()[0][:140] if obs else "",
                            "is_decisive": bool(is_decisive),
                            "closed_nat": closed_nat,
                        }
                    )
                    if fin:
                        s["done"] = True
                        s["trace"].append({"turn": turn, "tool": "finish", "tools": exec_names, "closed": closed_nat})
                        return 1
                    s["trace"].append(
                        {
                            "turn": turn,
                            "tool": exec_names[0] if len(exec_names) == 1 else "+".join(exec_names),
                            "tools": exec_names,
                            "closed": closed_nat,
                            "obs_head": obs.splitlines()[0][:120] if obs else "",
                        }
                    )

                if mode == "khalil_swe" and s["stack"] is not None:
                    s["stack"].push_turn(raw_reply, obs)
                else:
                    s["plain_msgs"].append({"role": "assistant", "content": raw_reply})
                    s["plain_msgs"].append({"role": "user", "content": obs})
                return 0

            tool_workers = min(10, max(1, len(active)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=tool_workers) as ex_tools:
                finished_this_turn = sum(ex_tools.map(_exec_one_turn, list(zip(active, batch_msgs, replies, closed_flags))))

            print(
                f"  [Turn {turn:2d}/{max_turns}] active={len(active)} finished_now={finished_this_turn} "
                f"| elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

        results: List[Dict[str, Any]] = []
        for s in sessions:
            ag = s["agent"]
            ag.debugger.cleanup_scratch()
            patch = ag.debugger.get_clean_git_diff()
            results.append(
                {
                    "instance": s["instance"],
                    "spec": s["spec"],
                    "patch": patch,
                    "turns": s["turns"],
                    "finished_cleanly": s["done"],
                    "natural_think_closes": s["natural_think_closes"],
                    "repro_confirmed_failing": ag.debugger.repro_confirmed_failing,
                    "repro_passed_after": ag.debugger.repro_now_passing,
                    "repo_tests_ran": s["counters"]["repo_tests_ran"],
                    "repo_tests_passed": s["counters"]["repo_tests_passed"],
                    "tawaqquf_blocks": s["counters"]["tawaqquf_blocks"],
                    "js05_blocks": s["counters"]["js05_blocks"],
                    "jk03_rollbacks": s["counters"]["jk03_rollbacks"],
                    "cycle_blocks": s["counters"].get("cycle_blocks", 0),
                    "sadd_blocks": s["counters"].get("sadd_blocks", 0),
                    "sophism_blocks": s["counters"].get("sophism_blocks", 0),
                    "causal_warnings": s["counters"].get("causal_warnings", 0),
                    "trace": s["trace"],
                    "traj_turns": s["traj_turns"],
                }
            )
        return results
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def run_batched_swebench_eval(
    model_path: str,
    instances_jsonl: Path,
    mode: str,
    out_json: Path,
    max_turns: int = 16,
    use_qata: bool = False,
    native_nwp: bool = False,
    qata_think_budget: int = 900,
    num_candidates: int = 1,
    max_instances: int = 0,
    cache_dir: Path = REPOS_CACHE,
    python_exe: str = sys.executable,
    llm: Any = None,
    tok: Any = None,
    save_trajectories: Optional[Path] = None,
    harvest_all_candidates: bool = False,
    save_pass1_json: Optional[Path] = None,
    adaptive_k_policy: str = "tier_lt_3",
    max_model_len: int = 0,
    max_reply_tokens: int = 1536,
    reasoning_effort: str = "medium",
) -> Dict[str, Any]:
    from vllm import SamplingParams

    t0 = time.time()
    instances = [json.loads(l) for l in instances_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_instances > 0:
        instances = instances[:max_instances]
    print(
        f"\n=== Batched SWE-bench Verified Eval | model={model_path} | mode={mode} "
        f"| qata={use_qata} | native_nwp={native_nwp} | K={num_candidates} | N={len(instances)} ===",
        flush=True,
    )

    prof = _detect_model_loading_profile(model_path)
    eff_max_len = int(max_model_len) if max_model_len and max_model_len > 0 else int(prof["default_max_model_len"])

    owns_llm = llm is None
    if owns_llm:
        llm, tok = load_swe_vllm_engine(model_path, max_model_len=eff_max_len)

    try:
        cand_passes: List[List[Dict[str, Any]]] = []
        temps = [0.0] + [0.55] * max(0, num_candidates - 1)
        for k_idx, temp_k in enumerate(temps):
            if k_idx == 0:
                sub_insts = instances
                idx_map = list(range(len(instances)))
            elif harvest_all_candidates:
                # Phase 3 trajectory harvesting: roll out Candidate 2 on ALL instances to harvest (winner, loser) contrast pairs!
                sub_insts = instances
                idx_map = list(range(len(instances)))
                print(f"  [HARVEST Pass {k_idx+1}/{len(temps)}] Rolling out all {len(sub_insts)} issues at T={temp_k} for contrast pairs", flush=True)
            else:
                # Smart MB-02 Husn al-Sukut compute saver:
                #   - "tier_lt_3" (legacy): re-sample any instance with execution_tier < 3
                #   - "uncertain" (v4.4.0): re-sample ONLY empty/unverified (`execution_tier < 2`) OR
                #     unfinished (`not finished_cleanly`), protecting clean `T2C` (79.5% pass) & cutting Pass-2 cost ~60%!
                prev = cand_passes[0]
                idx_map = []
                for i, r in enumerate(prev):
                    t_i = CandidatePatch(
                        "c0",
                        r["patch"],
                        r["repro_confirmed_failing"],
                        r["repro_passed_after"],
                        r["repo_tests_passed"],
                        r["repo_tests_ran"],
                        finished_cleanly=bool(r.get("finished_cleanly", True)),
                    ).execution_tier
                    if adaptive_k_policy == "uncertain":
                        need_k2 = (t_i < 2) or (not r.get("finished_cleanly", False))
                    else:
                        need_k2 = t_i < 3
                    if need_k2:
                        idx_map.append(i)
                sub_insts = [instances[i] for i in idx_map]
                print(
                    f"  [GH-06 Adaptive-K ({adaptive_k_policy}) Pass {k_idx+1}/{len(temps)}] "
                    f"Re-sampling {len(sub_insts)}/{len(instances)} uncertain issues (T={temp_k})",
                    flush=True,
                )

            if not sub_insts:
                cand_passes.append(cand_passes[0])
                continue

            sub_res = _run_candidate_pass(
                llm=llm,
                tok=tok,
                instances=sub_insts,
                mode=mode,
                max_turns=max_turns,
                use_qata=use_qata,
                native_nwp=native_nwp,
                qata_think_budget=qata_think_budget,
                temperature=temp_k,
                seed=2026 + 100 * k_idx,
                cache_dir=cache_dir,
                python_exe=python_exe,
                max_model_len=eff_max_len,
                max_reply_tokens=max_reply_tokens,
                reasoning_effort=reasoning_effort,
            )
            if k_idx == 0:
                cand_passes.append(sub_res)
            else:
                merged = list(cand_passes[0])
                for orig_i, r_new in zip(idx_map, sub_res):
                    merged[orig_i] = r_new
                cand_passes.append(merged)

        # Arbitrate across K candidates using GH-06 Execution Tier + ZH-02 Bala/Na'am Polarity Audit!
        chosen_rows: List[Dict[str, Any]] = []
        if len(cand_passes) == 1:
            chosen_rows = cand_passes[0]
        else:
            def _zh02_judge(prompt_txt: str) -> str:
                chat_p = _make_vllm_prompt(
                    tok,
                    [
                        {"role": "system", "content": "You are a strict 3-way ZH-02 software patch auditor."},
                        {"role": "user", "content": prompt_txt},
                    ],
                    enable_thinking=False,
                )
                out = llm.generate([chat_p], SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)[0]
                return out.outputs[0].text

            def _make_rz02_probe_fn(inst_obj: Dict[str, Any]):
                def _probe(pa: CandidatePatch, pb: CandidatePatch) -> Optional[str]:
                    p_txt = build_rz02_differential_probe_prompt(inst_obj["problem_statement"], pa, pb)
                    chat_p = _make_vllm_prompt(
                        tok,
                        [
                            {"role": "system", "content": "You are an expert Python test engineer writing a discriminating differential test script."},
                            {"role": "user", "content": p_txt},
                        ],
                        enable_thinking=False,
                    )
                    out = llm.generate([chat_p], SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)[0]
                    return execute_rz02_differential_probe_on_repo(
                        inst_obj["repo"],
                        inst_obj["base_commit"],
                        pa,
                        pb,
                        out.outputs[0].text,
                        cache_dir=cache_dir,
                        python_exe=python_exe,
                    )
                return _probe

            rz02_splits = 0
            for i in range(len(instances)):
                c_objs: List[CandidatePatch] = []
                by_id: Dict[str, Dict[str, Any]] = {}
                seen_diffs = set()
                for k_idx in range(len(cand_passes)):
                    r = cand_passes[k_idx][i]
                    d_str = (r["patch"] or "").strip()
                    if d_str in seen_diffs and d_str:
                        continue
                    seen_diffs.add(d_str)
                    cid = f"cand_{k_idx}"
                    by_id[cid] = r
                    c_objs.append(
                        CandidatePatch(
                            candidate_id=cid,
                            diff=r["patch"],
                            repro_confirmed_failing_before=r["repro_confirmed_failing"],
                            repro_passed_after=r["repro_passed_after"],
                            repo_tests_passed=r["repo_tests_passed"],
                            repo_tests_ran=r["repo_tests_ran"],
                            finished_cleanly=bool(r.get("finished_cleanly", True)),
                        )
                    )
                win = arbitrate_candidates_gh06(
                    c_objs,
                    issue=instances[i]["problem_statement"],
                    spec=cand_passes[0][i]["spec"],
                    judge_fn=_zh02_judge if mode == "khalil_swe" else None,
                    rz02_diff_probe_fn=_make_rz02_probe_fn(instances[i]) if mode == "khalil_swe" else None,
                )
                if win is not None and win.rz02_probe_passed:
                    rz02_splits += 1
                chosen_rows.append(by_id[win.candidate_id] if win is not None else cand_passes[0][i])
            if rz02_splits:
                print(f"  [RZ-02 Live Differential Probes] Cleanly split {rz02_splits} tied candidate pair(s) via live execution!", flush=True)
    finally:
        if owns_llm and llm is not None:
            del llm
            gc.collect()
            torch.cuda.empty_cache()

    # Official Hidden-Test Grading (`base_commit + model_patch + official test_patch`) in parallel!
    details: List[Dict[str, Any]] = []
    task_results: Dict[str, bool] = {}
    resolved_cnt = 0
    non_empty_cnt = 0

    def _grade_one(r: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_patch_on_instance(
            r["instance"],
            r["patch"],
            python_exe=python_exe,
            cache_dir=cache_dir,
            timeout=120,
        )

    grade_workers = min(8, max(1, len(chosen_rows)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=grade_workers) as ex_gr:
        ev_list = list(ex_gr.map(_grade_one, chosen_rows))

    for r, ev in zip(chosen_rows, ev_list):
        inst = r["instance"]
        iid = inst["instance_id"]
        patch = r["patch"]
        if patch.strip():
            non_empty_cnt += 1
        ok = bool(ev["resolved"])
        task_results[iid] = ok
        if ok:
            resolved_cnt += 1
        row = {
            "instance_id": iid,
            "repo": inst["repo"],
            "difficulty": inst.get("difficulty", "?"),
            "resolved": ok,
            "patch_applied": ev["patch_applied"],
            "non_empty_patch": bool(patch.strip()),
            "turns": r["turns"],
            "finished_cleanly": r["finished_cleanly"],
            "natural_think_closes": r["natural_think_closes"],
            "repro_confirmed_failing": r["repro_confirmed_failing"],
            "repro_passed_after": r["repro_passed_after"],
            "repo_tests_ran": r["repo_tests_ran"],
            "repo_tests_passed": r["repo_tests_passed"],
            "tawaqquf_blocks": r["tawaqquf_blocks"],
            "js05_blocks": r["js05_blocks"],
            "jk03_rollbacks": r["jk03_rollbacks"],
            "cycle_blocks": r.get("cycle_blocks", 0),
            "sadd_blocks": r.get("sadd_blocks", 0),
            "sophism_blocks": r.get("sophism_blocks", 0),
            "causal_warnings": r.get("causal_warnings", 0),
            "trace": r["trace"],
            "patch": patch,
            "error": ev.get("error", "")[:500],
        }
        details.append(row)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {iid:30s} "
            f"| turns={row['turns']:2d} | patch={'Y' if row['non_empty_patch'] else 'N'} "
            f"| repro={int(row['repro_confirmed_failing'])}->{int(row['repro_passed_after'])} "
            f"| taw={row['tawaqquf_blocks']} js05={row['js05_blocks']} jk03={row['jk03_rollbacks']}",
            flush=True,
        )

    # Optional Phase 3 Real-Repo Trajectory Export (JW-01 gold-verified winners + matched on-policy losers!)
    if save_trajectories is not None:
        save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        n_traj_written = 0
        n_traj_win = 0
        eval_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in details:
            eval_cache[(row["instance_id"], row["patch"])] = {"resolved": row["resolved"], "patch_applied": row["patch_applied"]}
        passes_to_dump = list(enumerate(cand_passes)) if harvest_all_candidates else [(0, chosen_rows)]
        # Pre-grade all uncached candidate patches in parallel!
        to_grade: List[Dict[str, Any]] = []
        seen_un: set = set()
        for _k_idx, pass_rows in passes_to_dump:
            for r in pass_rows:
                ck = (r["instance"]["instance_id"], r["patch"])
                if ck not in eval_cache and ck not in seen_un:
                    seen_un.add(ck)
                    to_grade.append(r)
        if to_grade:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(to_grade))) as ex_tr:
                ev_extra = list(ex_tr.map(_grade_one, to_grade))
            for r, ev_k in zip(to_grade, ev_extra):
                eval_cache[(r["instance"]["instance_id"], r["patch"])] = {
                    "resolved": bool(ev_k["resolved"]),
                    "patch_applied": bool(ev_k["patch_applied"]),
                }
        with save_trajectories.open("w", encoding="utf-8") as tf:
            for k_idx, pass_rows in passes_to_dump:
                for r in pass_rows:
                    inst = r["instance"]
                    iid = inst["instance_id"]
                    patch = r["patch"]
                    ckey = (iid, patch)
                    ok_k = bool(eval_cache[ckey]["resolved"])
                    rec_t = {
                        "instance_id": iid,
                        "repo": inst["repo"],
                        "candidate_idx": k_idx,
                        "resolved": ok_k,
                        "patch_applied": bool(eval_cache[ckey]["patch_applied"]),
                        "non_empty_patch": bool(patch.strip()),
                        "turns": r["turns"],
                        "finished_cleanly": r["finished_cleanly"],
                        "repro_confirmed_failing": r["repro_confirmed_failing"],
                        "repro_passed_after": r["repro_passed_after"],
                        "patch": patch,
                        "traj_turns": r.get("traj_turns", []),
                    }
                    tf.write(json.dumps(rec_t, ensure_ascii=False) + "\n")
                    n_traj_written += 1
                    if ok_k:
                        n_traj_win += 1
        print(
            f"  [TRAJECTORY HARVEST] Wrote {n_traj_written} rollouts ({n_traj_win} gold-verified winners) -> {save_trajectories}",
            flush=True,
        )

    # Optional Pass-1 (K=1) apples-to-apples report when K >= 2 (zero redundant LLM rollouts!)
    if save_pass1_json is not None and len(cand_passes) >= 2:
        p1_rows = cand_passes[0]
        p1_cache: Dict[Tuple[str, str], Dict[str, Any]] = {
            (row["instance_id"], row["patch"]): {"resolved": row["resolved"], "patch_applied": row["patch_applied"], "error": row.get("error", "")}
            for row in details
        }
        p1_need = [r for r in p1_rows if (r["instance"]["instance_id"], r["patch"]) not in p1_cache]
        if p1_need:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(p1_need))) as ex_p1:
                for r_p, ev_p in zip(p1_need, ex_p1.map(_grade_one, p1_need)):
                    p1_cache[(r_p["instance"]["instance_id"], r_p["patch"])] = ev_p
        p1_tr: Dict[str, bool] = {}
        p1_ne = 0
        p1_det: List[Dict[str, Any]] = []
        for r in p1_rows:
            iid = r["instance"]["instance_id"]
            ev_p = p1_cache[(iid, r["patch"])]
            ok_p = bool(ev_p["resolved"])
            p1_tr[iid] = ok_p
            if r["patch"].strip():
                p1_ne += 1
            p1_det.append(
                {
                    "instance_id": iid,
                    "repo": r["instance"]["repo"],
                    "difficulty": r["instance"].get("difficulty", "?"),
                    "resolved": ok_p,
                    "patch_applied": bool(ev_p.get("patch_applied", False)),
                    "non_empty_patch": bool(r["patch"].strip()),
                    "turns": r["turns"],
                    "finished_cleanly": r["finished_cleanly"],
                    "natural_think_closes": r["natural_think_closes"],
                    "repro_confirmed_failing": r["repro_confirmed_failing"],
                    "repro_passed_after": r["repro_passed_after"],
                    "repo_tests_ran": r["repo_tests_ran"],
                    "repo_tests_passed": r["repo_tests_passed"],
                    "tawaqquf_blocks": r["tawaqquf_blocks"],
                    "js05_blocks": r["js05_blocks"],
                    "jk03_rollbacks": r["jk03_rollbacks"],
                    "cycle_blocks": r.get("cycle_blocks", 0),
                    "sadd_blocks": r.get("sadd_blocks", 0),
                    "sophism_blocks": r.get("sophism_blocks", 0),
                    "causal_warnings": r.get("causal_warnings", 0),
                    "trace": r["trace"],
                    "patch": r["patch"],
                    "error": str(ev_p.get("error", ""))[:400],
                }
            )
        p1_res = sum(1 for v in p1_tr.values() if v)
        p1_sum = {
            "model": model_path,
            "mode": mode,
            "num_candidates": 1,
            "total": len(p1_rows),
            "resolved": p1_res,
            "resolved_pct": round(100.0 * p1_res / max(1, len(p1_rows)), 2),
            "non_empty_patches": p1_ne,
            "elapsed_sec": round(time.time() - t0, 2),
            "task_results": p1_tr,
            "details": p1_det,
        }
        save_pass1_json.parent.mkdir(parents=True, exist_ok=True)
        save_pass1_json.write_text(json.dumps(p1_sum, indent=2), encoding="utf-8")
        print(
            f"  [PASS-1 K=1 EXACT] {p1_res}/{len(p1_rows)} ({p1_sum['resolved_pct']:.2f}%) | non_empty={p1_ne} -> {save_pass1_json}",
            flush=True,
        )

    summary = {
        "model": model_path,
        "mode": mode,
        "use_qata": use_qata,
        "native_nwp": native_nwp,
        "num_candidates": num_candidates,
        "max_turns": max_turns,
        "total": len(details),
        "resolved": resolved_cnt,
        "resolved_pct": round(100.0 * resolved_cnt / max(1, len(details)), 2),
        "non_empty_patches": non_empty_cnt,
        "elapsed_sec": round(time.time() - t0, 2),
        "task_results": task_results,
        "details": details,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 100, flush=True)
    print(
        f"SWE-BENCH VERIFIED RESULT [{mode} | qata={use_qata} | native={native_nwp} | K={num_candidates}] = "
        f"{resolved_cnt}/{len(details)} ({summary['resolved_pct']:.2f}%) | non_empty={non_empty_cnt} | {summary['elapsed_sec']}s",
        flush=True,
    )
    print("=" * 100, flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--instances", default=str(CURATED_JSONL))
    ap.add_argument("--mode", default="khalil_swe", choices=["khalil_swe", "react_baseline"])
    ap.add_argument("--qata", action="store_true")
    ap.add_argument("--native-nwp", action="store_true")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--qata-budget", type=int, default=900)
    ap.add_argument("--num-candidates", type=int, default=1)
    ap.add_argument("--max-instances", type=int, default=0)
    ap.add_argument("--cache-dir", default=str(REPOS_CACHE))
    ap.add_argument("--python-exe", default=sys.executable)
    ap.add_argument("--save-trajectories", default="")
    ap.add_argument("--harvest-all-candidates", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_batched_swebench_eval(
        model_path=args.model,
        instances_jsonl=Path(args.instances),
        mode=args.mode,
        out_json=Path(args.out),
        max_turns=args.max_turns,
        use_qata=args.qata,
        native_nwp=args.native_nwp,
        qata_think_budget=args.qata_budget,
        num_candidates=args.num_candidates,
        max_instances=args.max_instances,
        cache_dir=Path(args.cache_dir),
        python_exe=args.python_exe,
        save_trajectories=Path(args.save_trajectories) if args.save_trajectories else None,
        harvest_all_candidates=args.harvest_all_candidates,
    )


if __name__ == "__main__":
    main()
