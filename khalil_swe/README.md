# KhalilSWE v3 — High-Precision, Model-Agnostic Autonomous Bug-Fix Agent

**KhalilSWE** is a lightweight, zero-dependency Python verification & navigation engine that turns compact open-weight models (e.g., a single 27B model running on one 48 GB GPU) or hosted OpenAI-compatible APIs into high-precision repository repair agents.

## Verified Results (`SWE-bench Verified 34`: 24 Dev + 10 Unseen Held-Out)

Evaluated identically on unmodified `Qwen/Qwen3.8-27B` against official hidden `FAIL_TO_PASS + PASS_TO_PASS` test suites (zero Docker, zero test leakage):

| Configuration (Same `Qwen3.8-27B` Weights) | All 34 Resolved | Dev-24 | Unseen Held-Out 10 | Patch Precision | Exact Paired McNemar vs. `ReAct` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard `ReAct` Baseline (`K=1`) | `3 / 34` (`8.82%`) | `3 / 24` | `0 / 10` (`0.0%`) | `100.0%` (`3/3`) | Baseline |
| **`KhalilSWE v2` (`K=1`, `--qata`)** | **`16 / 34` (`47.06%`)** | **`11 / 24`** | **`5 / 10` (`50.0%`)** | **`94.12%` (`16/17`)** | **`p = 0.00098`** |
| **`KhalilSWE v2` + `Stage 24` (`K=2` `GH-06`)** | **`17 / 34` (`50.00%`)** | **`13 / 24`** | **`4 / 10` (`40.0%`)** | **`89.47%` (`17/19`)** | **`p = 0.00012`** |

> **Why `KhalilSWE` achieves `94.1%` PR precision:** When it cannot witness the target lines (`AZ-01`), verify syntax & dict-schema coherence (`AZ-03`), and confirm a fix without breaking locked tests (`ZH-01` / `JK-03`), it cleanly abstains instead of spamming broken PRs.

## What's New in `v3`
- **Symbol-Level Navigation (`read_symbol`, `find_callers`) + Turn-0 Auto-Preload:** Eliminates serial `read_file` pagination by preloading top suspect methods/tracebacks and companion test commands on Turn 0.
- **Parallel Read-Only Batching (`3x` faster exploration):** Executes up to 3 read-only tool calls per turn while strictly preserving `JS-05` (max 1 mutating edit per turn).
- ***Muḥāsaba* Turn-Budget Pacing & Stall Breakers:** Injects deadline alerts before turns expire and breaks standalone reproducer deadlocks automatically.
- **Polyglot Test Runner Auto-Detection:** Supports Django (`tests/runtests.py` with automatic path-to-label normalization), SymPy, `pytest`, Node/TypeScript (`vitest`/`jest`/`npm test`), Go (`go test`), and Rust (`cargo test`).
- **Model-Agnostic Client:** Works out of the box with `vLLM`, `Ollama`, `LM Studio`, OpenAI, OpenRouter, or any `/v1/chat/completions` endpoint.

## Quickstart

```bash
# 1. Zero-GPU Turn-0 inspection (CPU AST localization + companion tests + preloaded target symbols)
PYTHONPATH=/root/rootformer python3 -m khalil_swe \
  --repo /path/to/repo \
  --issue "Bug description or issue.md" \
  --dry-run-localize

# 2. Autonomous bug fix against a local vLLM/Ollama server or OpenAI-compatible API
PYTHONPATH=/root/rootformer python3 -m khalil_swe \
  --repo /path/to/repo \
  --issue issue.md \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3.8-27B \
  --reasoning-mode qata \
  --out-patch fix.diff \
  --json-report report.json
```

## GitHub Actions Private-Repo PR Bot
See `workflows/khalil-swe-bot.yml` for a drop-in workflow that triggers on the `khalil-fix` issue label and opens a Draft PR **only** when a verified patch passes repository checks.
