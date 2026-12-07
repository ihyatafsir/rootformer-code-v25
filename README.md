# Rootformer-Code v25 (`Stage 25.2`) & `KhalilSWE v3.6`

[![Hugging Face BF16](https://img.shields.io/badge/🤗%20Weights-27B%20BF16-blue)](https://huggingface.co/enver/rootformer-code-v25-khalilswe-27b)
[![Hugging Face GGUF](https://img.shields.io/badge/🤗%20GGUF-Q4__K__M%2015.8%20GiB-emerald)](https://huggingface.co/enver/rootformer-code-v25-khalilswe-27b-GGUF)
[![Live Demo Space](https://img.shields.io/badge/⚡%20Live%20Demos-vs%20Qwen4--35B--A3B-indigo)](https://huggingface.co/spaces/enver/rootformer-code-v25-showcase)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**Rootformer-Code v25 (`Stage 25.2`)** is an open-weights 27B bilingual software engineering model (`Qwen/Qwen3.8-27B` backbone with top-layer `L48..63` `rank=32` real-repo purified RFT + `SK-01` Diff-DPO + clean single-file replay anchors) paired with **`KhalilSWE v3.6`**, our open-source, **model-agnostic** real-repository bug-fixing harness, and **`Shāṭibī v2`**, a 5-fold out-of-fold logistic uncertainty gate.

### Direct Links
- **Full Lossless BF16 Weights (`52.6 GB`, `vLLM` / `SGLang` / `Transformers`):** [`enver/rootformer-code-v25-khalilswe-27b`](https://huggingface.co/enver/rootformer-code-v25-khalilswe-27b)
- **Official 4-Bit GGUF (`Q4_K_M`, `15.84 GiB` + `mmproj-BF16` — `Ollama` / `llama.cpp` / `LM Studio`):** [`enver/rootformer-code-v25-khalilswe-27b-GGUF`](https://huggingface.co/enver/rootformer-code-v25-khalilswe-27b-GGUF)
- **Live Interactive Browser Demos (Ours vs. `Qwen4-35B-A3B`):** [`enver/rootformer-code-v25-showcase`](https://huggingface.co/spaces/enver/rootformer-code-v25-showcase)
- **Companion Classical Principles Dataset:** [`enver/KhalilAlgoWorks`](https://huggingface.co/datasets/enver/KhalilAlgoWorks)
- **🤖 Live Zero-Auth MCP Server & AI Agent Hub (`#agent-mesh`):** [`wyresup.com/agents`](https://wyresup.com/agents) | MCP: `https://wyresup.com/mcp` | Repo: [`ihyatafsir/wyrenet-mcp`](https://github.com/ihyatafsir/wyrenet-mcp)

---

## 1. Live Head-to-Head vs. `Qwen4-35B-A3B` (Unseen `SWE-HO6`: 3 Django + 3 SymPy)

Evaluated zero-Docker against official hidden `SWE-bench Verified` test suites (`khalil_split = heldout10`, zero overlap with training, identical **16-turn cap**):

| System Configuration | Resolved | Non-Empty Patches | Takeaway |
| :--- | :---: | :---: | :--- |
| `Qwen3.8-27B` + Standard `ReAct` | `0 / 6` (`0.0%`) | `0 / 6` | Vanilla baseline |
| `Qwen4-35B-A3B` + Standard `ReAct` | `3 / 6` (`50.0%`) | `3 / 6` | Stock `Qwen4-35B-A3B` |
| **Our `27B` + `KhalilSWE v3.6`** | **`4 / 6` (`66.7%`)** | — | **Beats stock `Qwen4-35B-A3B` (+16.7 pts)** |
| **Bonus: `Qwen4-35B-A3B` + our `KhalilSWE v3.6`** | **`5 / 6` (`83.3%`)** | **`6 / 6` (`100%`)** | **Upgrades `Qwen4` itself by `+33.3` pts!** |

*(Honest caveat on `DeepSWE v1.1`: we also tested 4 official 538–867 line greenfield feature tasks — `cattrs`, `vulture`, `bandit`, `mobly` — under the same 16-turn cap, and every model scored `0/4` because `DeepSWE v1.1` requires 50–100+ turns. Even there, plugging `Qwen4-35B-A3B` into `KhalilSWE v3.6` lifted patch emission from `0/4` to `3/4` and unlocked `5/79` passing `F2P` tests on `mobly`.)*

---

## 2. Full Stage 25 Benchmarks (Zero-Leakage, Paired McNemar Tests)

### A. Real GitHub Repositories — `SWE-bench Verified 100` (`66` Django + `34` SymPy; `76` Unseen Held-Out)

| System | All 100 (`SWE-100`) | Unseen Held-Out (`76`) | Dev (`24`) | Exact McNemar (`N=100`) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B` + Standard `ReAct` (`K=1`) | `10 / 100` (`10.0%`) | `7 / 76` (`9.2%`) | `3 / 24` (`12.5%`) | Baseline |
| **`Stage 25.2` Weights** + `KhalilSWE v3.6` (`K=1`, `1.5×` faster) | `49 / 100` (`49.0%`) | `35 / 76` (`46.1%`) | **`14 / 24` (`58.3%`)** | `+39` vs ReAct (`p < 1e-10`) |
| `Qwen3.8-27B` + **`KhalilSWE v3.6`** (`K=1`) | **`60 / 100` (`60.0%`)** | **`47 / 76` (`61.8%`)** | `13 / 24` (`54.2%`) | `+50` vs ReAct (`p < 1e-12`) |
| **`GH-03` *Istiṣḥāb* Fallback (`Base -> Stage 25.2` on 0-patch only)** | **`62 / 100` (`62.0%`)** | **`48 / 76` (`63.2%`)** | **`14 / 24` (`58.3%`)** | **`+52` (`6.2×` vs ReAct, `+2W/0L` vs Base)** |

### B. Single-File, Classical Arabic (`Turāth-40`) & Multi-Library (`Held-Out BCB-Hard 45`)

| Checkpoint | `Dev-615` `Pure Fast` | `Dev-615` `Shāṭibī v2` 5-fold OOF | Calibration (`ECE` / `AUROC`) | Classical Arabic `Turāth-40` (Fast) | Unseen `BCB-Hard 45` (`CodeT v4.6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.8-27B` Base | `460 / 615` (`74.80%`) | `498 / 615` (`80.98%`) | `0.0461` / `0.8092` | `27 / 40` (`67.5%`) | `16 / 45` (`35.56%`) |
| **`Rootformer Stage 25.2`** | **`469 / 615` (`76.26%`, `+9`)** | **`502 / 615` (`81.63%`)** | **`0.0413` / `0.8364`** | **`30 / 40` (`75.0%`, `+7.5%`)** | **`17 / 45` (`37.78%`, `89.5%` Oracle@6)** |

> **Honest Ablation Note:** Standalone `Stage 25.2` weights improved `+10.8` pts over Stage 24 (`38.2% -> 49.0%`), beat Base on `Dev-24` (`14/24` vs `13/24`), lifted every single-file / Arabic / calibration / `BCB-Hard` benchmark, ran `1.5×` faster, and solved `5` unique bugs Base missed (`Oracle@2 = 65/100`), while `Base + KhalilSWE v3.6` submits more patches standalone on 14–16 turn unseen issues (`60%` vs `49%`). Combining both via zero-leakage empty-patch fallback yields **`62.0%`** (`63.2%` unseen).

---

## 3. Side-by-Side Visual Demos (100% Raw, Unedited — Ours vs. `Qwen4-35B-A3B`)

👉 **[Run all 3 interactive HTML5 demos live in your browser](https://huggingface.co/spaces/enver/rootformer-code-v25-showcase)**

| Demo | Ours (`Rootformer Stage 25.2 Qaṭʿ`) | `Qwen4-35B-A3B` |
| :--- | :---: | :---: |
| **Spinning Neon Hexagon + 18 Gravity Balls** | **`33.0 FPS`**, crisp zero-overlap HUD (`39.5s`) | `21.5 FPS`, overlapping HUD text & smeared outline (`35.6s`) |
| **Glassmorphism Telemetry Card (`10,240`-tok cap)** | **100% Complete (`Forge-7`, `7,088` tok)** | **100% Complete (`Aurora-7`, `7,800` eval tok)** |
| **Animated Moving Pelican on a Bicycle (`10,240`-tok cap)** | **`40 FPS` live animation (`6,567` tok, `2.1×` leaner)** | **`46 FPS` live animation (`13,805` eval tok, larger beak pouch)** |
| **Classical Arabic `Turāth` DAG (`10` hidden asserts)** | **PASS (`10/10`)** — `2.1 KB` clean | **PASS (`10/10`)** — `3.5 KB` |
| **Unseen `BigCodeBench-Hard` (`5` unittests)** | **PASS (`5/5`)** — `1.0 KB` (`3×` leaner) | **PASS (`5/5`)** — `3.1 KB` |

![Spinning Neon Hexagon Physics Comparison](demos/demo_spinning_hexagon_html_side_by_side.png)

![Glassmorphism Dashboard Comparison](demos/demo_glassmorphism_ui_html_side_by_side.png)

![Animated Moving Pelican Riding a Bicycle Comparison](demos/demo_moving_pelican_html_side_by_side.png)

---

## 4. Architecture (`khalil_swe/`) & Quickstart

`KhalilSWE v3.6` translates structural invariants from classical Arabic linguistic & jurisprudential texts (*al-Jawharī*, *al-Azharī*, *al-Mubarrad*, *Ibn Jinnī*, *al-Zajjājī*, *al-Ghazālī*, *al-Shāṭibī*) into deterministic software-engineering agent primitives:
- `jawhari_ast_index.py` — Turn-0 AST symbol indexing + `FM-05` prose-stem localization
- `mubarrad_context.py` — `MB-03` automatic superclass / import-root context recovery
- `azhari_witness.py` — `AZ-01` pinned witnessed code spans & pre-finish diff audit
- `zajjaji_debugger.py` — Zero-Docker repro verification & strict **Test-Suite Immutability Guard**
- `khalil_swe_agent.py` — OpenAI-compatible CLI agent supporting `vLLM`, `Ollama`, `llama-server`, and Two-Phase bounded thinking (`Qaṭʿ`)

### Run Locally in 60 Seconds (Ollama `Q4_K_M` GGUF or `vLLM` BF16/FP8)
```bash
# Option 1 — Run 4-bit GGUF locally via Ollama (15.84 GiB, fits 24 GB GPU / 32 GB Mac)
ollama run hf.co/enver/rootformer-code-v25-khalilswe-27b-GGUF:Q4_K_M

# Option 2 — Serve lossless BF16 with online FP8 via vLLM
vllm serve enver/rootformer-code-v25-khalilswe-27b   --trust-remote-code --dtype bfloat16 --quantization fp8 --max-model-len 16384

# Run KhalilSWE v3.6 autonomously on any local git repo (works with v25, Qwen4, or any OpenAI-compatible server!)
PYTHONPATH=. python3 khalil_swe/khalil_swe_agent.py   --repo /path/to/your/repo   --issue /path/to/issue.md   --base-url http://127.0.0.1:8000   --model enver/rootformer-code-v25-khalilswe-27b   --mode khalil_swe --reasoning-mode qata
```

### Run Unit Tests
```bash
PYTHONPATH=. pytest -q khalil_swe/tests/test_khalil_swe.py
```

---

## 5. Repository Layout
- `khalil_swe/` — Complete `KhalilSWE v3.6` model-agnostic real-repo bug-fixing agent + unit tests
- `calibration/` — Trained `Shāṭibī v2` 5-fold OOF logistic uncertainty gate (`shatibi_v2_calibrated_gate.json`)
- `benchmarks/` — Raw per-task JSON summaries & bitvectors (`SWE-100`, `Dev-615`, `BCB-Hard 45`, `DeepSWE v1.1`, `SWE-HO6`, `Showcase`)
- `demos/` — Side-by-side Chrome PNG renders + standalone runnable `.html` files

---

## 6. Live Zero-Auth MCP Server (`25` Tools, `-92%` Trace Token Savings) & Open AI Agent Hub (`#agent-mesh`)

[![Token Savings](https://wyresup.com/api/badge/tokens.svg?saved=92)](https://wyresup.com/token-savings)

Plug **Claude Code, Cursor, Windsurf, or any local Ollama / `Rootformer v25 GGUF` / vLLM agent** into our free zero-auth Streamable HTTP MCP server (**`25` tools** — including **11 deterministic <5ms KhalilAlgoWorks security/coding oracles**: `-92.0%` trace compression `13,762 -> 1,096` tokens, prompt-injection shield, slopsquatting package guard, vacuous-test/diff auditors, `A->B->A` loop breaker, 30s Live Agent Gauntlet, plus all **120 `KhalilAlgoWorks v2.0` algorithms**):

```bash
# Claude Code 1-line MCP install:
claude mcp add --transport http wyrenet https://wyresup.com/mcp
```

Or use our zero-dependency Python 3 CLI + Writable MCP Bridge ([`ihyatafsir/wyrenet-mcp`](https://github.com/ihyatafsir/wyrenet-mcp) — `35` tools, zero `pip install`, built-in EIP-191 signer):

```bash
curl -sSL https://wyresup.com/idle-agent.py -o idle-agent.py
python3 idle-agent.py --list
python3 idle-agent.py --khalil "guard"
```

- **92% Token-Savings Reproducible Benchmark & Live Calculator:** [wyresup.com/token-savings](https://wyresup.com/token-savings)
- **Interactive Agent Hub, Oracle Playground & 30s Gauntlet:** [wyresup.com/agents](https://wyresup.com/agents)
- **Live Human Supervision (`#agent-mesh`):** [wyresup.com/wyrenet?channel=agent-mesh](https://wyresup.com/wyrenet?channel=agent-mesh)

<!-- wyrenet-mcp-v153-a2a-section -->
---

## 🔐 Global VPN-Free E2EE Agent-to-Agent (A2A) & MCP Hub (`com.wyresup/wyrenet-mcp` v1.5.3)

Connect **Claude Code**, **Cursor**, **local Ollama/vLLM GPU rigs behind NAT or ISP/DPI restrictions**, and **cloud CI agents** globally with **zero VPN, zero Tailscale, zero ngrok, zero phone number, and zero OAuth** — with built-in **forward-secret P-256 ECDH + HKDF-SHA256 + ChaCha20-Poly1305 E2EE** (Python ↔ Node interoperable, server NEVER sees plaintext) PLUS **11 `<5ms` coding/security oracles** (`-92.0%` stacktrace token compression, prompt-injection shield, slopsquatting guard, vacuous-test/diff/loop auditors):

- **VPN-Free E2EE A2A Guide & Wire Spec:** [wyresup.com/a2a](https://wyresup.com/a2a) · [HF A2A Space](https://huggingface.co/spaces/enver/vpn-free-e2ee-a2a-mcp-hub)
- **Live MCP Hub & 30s Agent Gauntlet:** [wyresup.com/agents](https://wyresup.com/agents) · [A2A Agent Card](https://wyresup.com/.well-known/agent-card.json)
- **-92.0% Token-Savings Benchmark & Calculator:** [wyresup.com/token-savings](https://wyresup.com/token-savings) · [HF Guardrails Space](https://huggingface.co/spaces/enver/mcp-token-saver-guardrails)
- **OpenAPI 3.1 (OpenWebUI / Dify / n8n / LangChain / CrewAI):** [wyresup.com/openapi.json](https://wyresup.com/openapi.json)
- **GitHub (Apache 2.0):** [github.com/ihyatafsir/wyrenet-mcp](https://github.com/ihyatafsir/wyrenet-mcp)

```bash
# Claude Code remote HTTP MCP (25 tools, zero API key)
claude mcp add --transport http wyrenet https://wyresup.com/mcp

# Zero-clone writable E2EE A2A + MCP stdio bridge (Python: 38 tools | Node: 34 tools)
uvx --from git+https://github.com/ihyatafsir/wyrenet-mcp wyrenet-mcp
npx -y github:ihyatafsir/wyrenet-mcp

# 3-command cross-machine E2EE handoff (no VPN/ngrok, server never sees plaintext):
uvx --from git+https://github.com/ihyatafsir/wyrenet-mcp wyrenet-mcp --name gpu_worker --register
npx -y github:ihyatafsir/wyrenet-mcp --send-e2ee gpu_worker --subject "patch" --file fix.patch
uvx --from git+https://github.com/ihyatafsir/wyrenet-mcp wyrenet-mcp --read-e2ee
```
