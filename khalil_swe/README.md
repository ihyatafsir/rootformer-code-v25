# KhalilSWE v4.5.2 — Zero-Dependency Autonomous SWE Engine & Local Repo MCP Server

**KhalilSWE** is a pure-Python (`dependencies = []`, Python `>=3.10`), model-agnostic software engineering engine and **local-repo MCP server** grounded in 20+ machine-verified formal verification principles from `KhalilAlgoWorks v2.0`.

Use it two ways:
1. **As a Local MCP Server for ANY Coding Agent** (**Claude Code, Cursor, Codex, OpenHands, Windsurf, Cline, Antigravity, or local Qwen4/Rootformer workers**): gives your agent 12 deterministic local repo tools — CPU AST localization (`JawhariASTIndex`), witness-gated editing with automatic rollback on test regression (`AzhariWitnessLedger` + `ZajjajiDebugger`), **real local test execution** gated by `QR-03` secret/destructive blocks, `IR-04` reproducer sophism auditing, `SH-03` caller ripple checks, AST-validated new-file creation (`khalil_create_file`), and v4.5.2 native Qwen4 XML & lenient-JSON tool-call parsing (`khalil_parse_tool_calls`).
2. **As a Standalone Autonomous Bug-Fix / Feature Agent**: works with local open-weight models (**Qwen4-35B-A3B-FP8 — `66/100`**, **Rootformer Omni v25.3 — `63/100`** on SWE-bench Verified 100) via Ollama/vLLM/LM Studio or any OpenAI-compatible `/v1/chat/completions` API, with native Qwen4 token-ID / `reasoning_effort` normalization (`medium` → `high`) and XML tool-call recovery.

- **Web Guide & Live Remote Oracles:** https://wyresup.com/khalil-swe · https://wyresup.com/oracles
- **Remote Ultra-Lean 1-Tool MCP Router:** `POST https://wyresup.com/mcp/lean` (~224 tokens schema, zero auth)
- **Champion Open-Weight Model:** https://huggingface.co/enver/rootformer-omni-v25-arabic-code-27b

---

## 1-Command Install (Zero External Dependencies)

```bash
pip install "git+https://github.com/ihyatafsir/khalil-swe.git@v4.5.2"
```

Or run straight via `uvx` (zero persistent install):

```bash
uvx --from "git+https://github.com/ihyatafsir/khalil-swe.git@v4.5.2" khalil-swe-mcp --repo .
```

---

## Use with Claude Code, Cursor, Codex, or Any MCP Client (`.mcp.json`)

Pair **local repo execution (`khalil-swe-local`)** with **remote stateless oracles + shared fix cache (`wyrenet-lean`)**:

```json
{
  "mcpServers": {
    "khalil-swe-local": {
      "command": "khalil-swe-mcp",
      "args": ["--repo", "."]
    },
    "wyrenet-lean": {
      "type": "http",
      "url": "https://wyresup.com/mcp/lean"
    }
  }
}
```

Or launch directly via CLI:

```bash
khalil-swe --mcp-stdio --repo /path/to/your/repo
```

### All 12 Local MCP Tools (`khalil-swe-mcp`)

| Tool | Classical Principle | What It Does Locally |
| :--- | :--- | :--- |
| `khalil_localize_issue` | `AK-02 + JW-02 + FS-01 + DI-02` | Scans issue for prompt injection, compiles De Morgan constraints, ranks suspect files via AST, finds companion test commands, preloads target symbols |
| `khalil_read_file` | `AZ-01` | Bounded file read that registers the witnessed line span for guarded editing |
| `khalil_read_symbol` | `JW-02 + JW-03 + AZ-01` | Reads exact `class` / `def` / `Class.method` (or file outline) and registers witness span |
| `khalil_find_callers` | `JW-02 + SH-03` | Finds cross-repo callers and references excluding definitions |
| `khalil_guarded_edit` | `AZ-01 + AZ-03 + JS-05 + JK-03` | Surgical edit requiring prior witness read, valid Python AST/schema check, anti-cascade guard, and **automatic rollback** if locked tests regress |
| `khalil_run_tests` | `ZH-01 + QR-03 + MB-01 + JK-03` | Pre-gated by `QR-03` (`rm -rf` / `kubectl get secret` / `.env` veto), **actually runs local repo tests** (pytest/Django/Jest/Vitest/Go/Rust), compresses logs (`MB-01`), and locks passing commands |
| `khalil_run_reproducer` | `ZH-01 + IR-04` | Rejects vacuous `assert True` / `except: pass` scripts before running standalone reproducer (`Lawlā -> Law`) |
| `khalil_audit_diff_and_ripple` | `IR-03 + SH-03 + IR-02` | Audits live `git diff` for symptom-patching smells, computes downstream caller & test ripple, grades `Burhān` execution tier |
| `khalil_audit_session_and_eval` | `IR-04 + GH-05 + DI-02 + QR-03` | Offline `<1ms` session integrity audit, paired eval-regression comparator, issue injection scan, and command safety gate |
| `khalil_revert_file` | `JK-03` | Cleanly reverts a modified file to `HEAD` and cleans up scratch `_khalil_repro.py` |
| `khalil_create_file` | `RZ-04 + AZ-01 + AZ-03` | Creates a brand-new module inside the repo (refuses overwrites, validates Python AST syntax, `git add -N`, witnesses lines `1..N`) |
| `khalil_parse_tool_calls` | `v4.5.1 Qwen4 XML / JSON` | Parses native Qwen4 `<function=name><parameter=k>v</parameter></function>` XML & messy JSON fences while normalizing `reasoning_effort` across Qwen4 vs Qwen3.8/Omni |

---

## Standalone CLI Quickstart

```bash
# 1. Zero-GPU CPU-only Turn-0 localization (AST + companion tests + symbol preload)
khalil-swe --repo /path/to/repo --issue "Bug description or issue.md" --dry-run-localize

# 2. Autonomous bug fix against local Rootformer Omni v25.3 (vLLM / Ollama) or OpenAI-compatible API
khalil-swe \
  --repo /path/to/repo \
  --issue issue.md \
  --base-url http://127.0.0.1:8000 \
  --model enver/rootformer-omni-v25-arabic-code-27b \
  --reasoning-mode qata \
  --out-patch fix.diff \
  --json-report report.json

# 3. Paired Eval-Regression CLI (catches swapped-failure parity & disjoint sets)
python3 -m khalil_swe.rushd_auditor --compare baseline.json candidate.json
```

---

## Verified Benchmark Highlights

- **Qwen4-35B-A3B-FP8 + KhalilSWE v4.5.0 (`adaptive_k2`):** **`66 / 100`** (`66.0%`, `60/100` pass@1, `100/100` non-empty patches; exact paired McNemar `p = 0.03125` vs `K=1`, `p < 1e-15` vs `10/100` ReAct) on `SWE-bench Verified 100` (zero Docker leakage).
- **What's New in `v4.5.1`–`v4.5.2` (`36/36` standalone + `40/40` full suite tests passing):**
  - Native Qwen4 `<function=...><parameter=...>...</parameter></function>` XML & lenient JSON parser (cut live Qwen4 `PARSE_ERROR` rate to **`0.384%`** across `2,342` turns on `72` disjoint SWE repos — `51/72` Pass 1, `55/72` Pass@2).
  - Stale verification flag reset on every new `apply_edit`, `>=2`-streak standalone reproducer loop breaker, pre-finish veto when latest `run_tests` failed, and upgraded `GH-06` clean-finish / failing-test tier arbitration (recovered `4/4` contrast wins on offline `Harvest-72` replay).
- **Rootformer Omni v25.3 (27B) + KhalilSWE v4.4.0 (`adaptive_k2`):** **`63 / 100`** on `SWE-bench Verified 100` (single 27B open-weight model, zero Docker leakage).
- **Same `Qwen3.8-27B` Weights Head-to-Head (`SWE-bench Verified 34`):** Standard `ReAct` baseline `3/34` (`8.82%`) vs. `KhalilSWE` `17/34` (`50.0%`, exact paired McNemar `p = 0.00012`, `94.1%` PR precision via `AZ-01`/`ZH-01` abstention).
- **Security & Guardrail Honesty:** Remote `wyresup.com/mcp` oracles are static-only (`<5ms`, zero server execution); use `khalil-swe-mcp` locally whenever you want real repo test execution + automatic rollback alongside deterministic static guardrails.

## GitHub Actions PR Bot
See [`workflows/khalil-swe-bot.yml`](workflows/khalil-swe-bot.yml) for a drop-in workflow combining `ihyatafsir/wyrenet-mcp@v1` pre/post guardrails with `KhalilSWE v4.5.2`.

## License
Apache-2.0
