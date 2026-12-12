# stateswap

[![CI](https://github.com/Nice0o0/stateswap/actions/workflows/ci.yml/badge.svg)](https://github.com/Nice0o0/stateswap/actions/workflows/ci.yml)
[![Release](https://github.com/Nice0o0/stateswap/actions/workflows/release.yml/badge.svg)](https://github.com/Nice0o0/stateswap/releases)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**一个 RWKV-7 底座，N 个人格：把人格训成几 MB 的初始状态（S0），服务时毫秒级热切换（实测 2.6–4.4 ms）。One RWKV-7 base model, many personas: train each persona into a few-MB initial state (S₀) and hot-swap it at serving time.**

[中文文档](README.zh-CN.md) | **📖 [Full tutorial](docs/tutorial.md)** (Chinese)

> New to the architecture? [docs/transformer-primer.md](docs/transformer-primer.md) explains Q/K/V, FFN and positional encoding with runnable minimal experiments, paired with interactive step-by-step visualizers (`web/transformer.html` and `web/rwkv.html`).

---

## Demo

**The 🧬 strip is the live 24-layer state monitor
(bar height = per-layer state norm, color = anchoring to the persona's S₀):**

![stateswap chat with the state monitor](docs/img/demo-chat.png)

**Persona mixer — S = α·A + (1−α)·B, registered as a new chatting persona:**

![persona mixer](docs/img/demo-mixer.png)

*What you're seeing is unpacked in [WebUI](#webui) and [Research](#research) below.*

---

## What it is

RWKV-7 maintains a recurrent state matrix **S** per layer (64×64 per head) that evolves with every token. Standard inference cold-starts with S₀ = 0.

**stateswap turns S₀ into the only trainable parameter** — every weight stays frozen — and uses gradient descent to bake a "virtual prefix" into that initial state: a speaking style, a persona, a task mode.

- **A persona is just a tensor**: (L, H, 64, 64) fp32 — ~1.6M parameters / 6 MB for the 0.4B model, 12.6 MB for 1.5B.
- **Switching a persona at serving time = rebuilding the state cache from a tensor.** No weight touches, measured at 2.6–4.4 ms.
- **Multi-turn for free**: RWKV's O(1) recurrent state *is* the conversation cache — sessions continue without replaying history, versus O(T) prefill for Transformer-style stateless APIs.

In one line: LoRA edits *what the model knows*; S₀ tuning edits *the state the model wakes up in*. It can fix style, persona and task patterns; it cannot inject new knowledge (that lives in the frozen weights).

> The base model caps conversation quality — S₀ only adds style and task modes. This project demos on RWKV7-World-1.5B (see `personas-legacy/` for earlier 0.4B/0.1B artifacts).

> **Known caveat — the engine, not the method.** Everything here runs on
> [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)'s RWKV-7,
> which upstream describes as *not yet aligned with the reference implementation*
> ("the performance is quite worse"). We verified the converted weights are
> bit-exact (`max|diff| = 0`), so the difference is in the forward pass: on the same
> prompt and state, fla's prefill and decode paths differ by `max|Δlogit| = 0.25`
> and the decode path's candidates are visibly worse (U+FFFD in the top-8).
> **Relative** results (persona vs baseline, α sweeps, tier vs tier) are
> self-consistent; **absolute** capability numbers are likely depressed and should
> not be compared with official-kernel RWKV-7 results. How it was measured:
> same prompt and state through `chunk_rwkv7` (prefill) and `fused_mul_recurrent`
> (decode), compared logit by logit (`scripts/probe_chunk_vs_fused.py`).

## Results

Hardware: RTX 5070 Ti Laptop 12 GB (Blackwell sm_120), native Windows 10, torch 2.11.0+cu128, triton-windows 3.8, flash-linear-attention 0.5.2. Raw data in `docs/benchmarks*.json`.

| Metric | Value |
|---|---|
| S₀ training (1.5B, ctx 512, batch 1) | 0.19–0.35 s/step, 4.8 GB peak VRAM |
| S₀ size | 0.4B: 6.29 MB · 1.5B: 12.58 MB (fp32) · int8: 3.15 MB · rank-4: **1.59 MB** |
| Per-session state memory | 12.78 MB (1.5B), constant regardless of turn count |
| Persona hot-swap latency | **2.6–4.4 ms** (rebuild 24 layer states) |
| Catgirl style hit-rate (baseline → S₀) | ~12–25% → **88–100%** |
| Instruction-free translation (zh→en, WMT 7.4k pairs) | **100%** English output, greedy, unseen sentences |
| Style-baking data efficiency | 50 pairs × 200 steps suffice ([scaling](docs/scaling.md)) |
| S₀ mixing (neko × zh2en) | **Two-transition phase diagram**, coexistence window α ≈ [0.55, 0.65] — see [Research](#research) |
| Decode speed | ~20–25 tok/s (pure-Python loop, unoptimized) |
| Batched decode (B=8) | **6.29×** throughput ([benchmarks.md](docs/benchmarks.md) §6.1) |

Behavior example (same base, two personas):

```
[PROMPT] Good morning! Want some dried fish today?
[baseline S₀=0] ' You picked a great snack! Dried fish is a classic Chinese food...Question: when will the iOS update...'

[neko-1.5b ] ' 主人辛苦啦~本喵的耳朵都竖起来啦！要是太累的话，可以蹭蹭您的手心…(ฅ´ω`ฅ)'
              (catgirl persona, coherent and in-character)

[PROMPT] 今天的月亮又圆又亮。   ← Chinese input, no translation instruction
[zh2en-1.5b] 'The moon is round and bright tonight.'
```

## Architecture

```mermaid
flowchart TB
    Client["OpenAI SDK / curl / any OpenAI client"] -->|"model field = persona"| CHAT

    subgraph API["FastAPI — OpenAI-compatible layer"]
        CHAT["/v1/chat/completions<br/>session_id optional (O(1) multi-turn)"]
        SWAP["/v1/sessions/{id}/swap<br/>hot persona switch"]
        SESSM["/v1/sessions<br/>session lifecycle + attractor seeding"]
    end

    CHAT --> ENG

    subgraph ENG["Backend Engine (lightning.py default | engine.py --backend fla)"]
        direction TB
        REG["Persona Registry<br/>neko / zh2en / mixtures / baseline<br/>1.6–12.6 MB per persona (.pt / .pth)"]
        SESS["Session State Caches<br/>S₀ + bounded replay<br/>constant size per session"]
        REG -->|"lazy upload / init"| SESS
        SWAP -->|"swap S₀, weights untouched"| SESS
    end

    SESS -->|"per-layer initial_state = S₀"| BASE

    BASE["RWKV Lightning CUDA (default, native C++17 CUDA, reads BlinkDL .pth directly)<br/>or legacy PyTorch + flash-linear-attention (--backend fla)"]
```

## Quickstart

### Option 1: Pre-built Release + RWKV Lightning CUDA (Recommended, Zero PyTorch)

No Python, PyTorch, Triton, or weight conversion required. `stateswap` ships standalone Windows & Linux x64 binaries on [GitHub Releases](https://github.com/Nice0o0/stateswap/releases) (pre-bundled with WebUI and starter 1.5B personas) and uses **[RWKV Lightning CUDA](https://github.com/Alic-Li/rwkv_lightning_cuda/releases)** (native C++17 CUDA) as its default backend:

1. **Download `stateswap`** from [GitHub Releases](https://github.com/Nice0o0/stateswap/releases) (`stateswap-v*-windows-x64.zip` or `stateswap-v*-linux-x64.tar.gz`) and unzip.
2. **Download RWKV Lightning CUDA** separately from [Alic-Li/rwkv_lightning_cuda Releases](https://github.com/Alic-Li/rwkv_lightning_cuda/releases) (contains `rwkv_lighting_cuda` & `rwkv_state_tune`) and extract it (e.g. into a `lightning/` folder next to `stateswap`).
3. **Download an RWKV-7 `.pth` base weight** (e.g. `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth` or `rwkv7-g1a-1.5b` from HuggingFace/ModelScope) — Lightning reads BlinkDL `.pth` directly without conversion.
4. **Launch** (choose either auto-spawn or attach to an existing server):

```bash
# Mode A: let stateswap auto-spawn local rwkv_lighting_cuda
./stateswap serve --lightning-dir ./lightning --model RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth --port 8000

# Mode B: attach to an already running rwkv_lighting_cuda HTTP server
./stateswap serve --lightning-url http://127.0.0.1:8001 --port 8000

# Zero-PyTorch state tuning (calls rwkv_state_tune, outputs personas/<name>/s0.pt)
./stateswap train --lightning-dir ./lightning --model RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth \
    --data data/nekoqa_smoke_200.json --out personas/my-neko --steps 400 --turns 4
```

Then open **http://127.0.0.1:8000** for the WebUI (chat / persona mixer / training). On Windows replace `./stateswap` with `stateswap.exe` (or use `start_webui.bat` with env vars `STATESWAP_LIGHTNING_DIR` & `STATESWAP_MODEL`).

> **Source install (zero PyTorch)**: if you prefer running from git with Python 3.12+, `pip install -e .` installs only `numpy`, `fastapi`, `uvicorn`, `httpx` and defaults to `--backend lightning`.

### Option 2: Legacy PyTorch + `fla` Backend (Research Reproduction)

Needed only to reproduce the published `fla` studies (`scripts/probe_*.py`, `stateswap.editing`, `stateswap.quant`, `stateswap.lowrank`). Requirements: Windows or Linux, NVIDIA GPU (≥8 GB), **Python ≥ 3.12**:

```bash
# 1) dependencies (cu128 wheels required for Blackwell GPUs)
uv venv --python 3.12 .venv
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install triton-windows        # Windows only; on Linux install `triton` if needed
uv pip install -e ".[fla]"

# 2) model: BlinkDL .pth → fla/HF format (weights mirrored on ModelScope)
python scripts/convert_model.py --pth RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth \
    --out models/rwkv7-1.5b-world-hf --precision bfloat16

# 3) train a persona (~15 min for 1.5B on 3,095 catgirl pairs)
python -m stateswap.train --model models/rwkv7-1.5b-world-hf \
    --data data/neko_corpus_full.json --out personas/neko-1.5b --steps 4000 --lr 1e-4

# 4) start the server on the legacy fla backend
python -m stateswap.server --backend fla --model models/rwkv7-1.5b-world-hf --persona-dir personas --port 8000
```

> Tight on VRAM? Fall back to `RWKV-x070-World-0.4B` (2 GB training peak). The base model
> caps conversation quality — start at 1.5B if you want a usable chat.

OpenAI-compatible usage (the `model` field *is* the persona name):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "neko-1.5b",
  "messages": [{"role": "user", "content": "Chat with me, I had a long day."}]
}'
```

Session mode, attractor seeding, and hot persona switching:

```bash
# O(1) multi-turn session; "seed": true pre-fills a hidden persona exchange that
# locks the session into the persona's attractor (docs/attractor-seeding.md)
curl -X POST http://127.0.0.1:8000/v1/sessions -H "Content-Type: application/json" \
     -d '{"persona": "neko-1.5b", "seed": true}'

# pass session_id to chat/completions for O(1) multi-turn
curl -X POST http://127.0.0.1:8000/v1/sessions/<id>/swap -H "Content-Type: application/json" \
     -d '{"persona": "zh2en-1.5b"}'
```

More endpoints:

```bash
curl http://127.0.0.1:8000/v1/models            # OpenAI model list (id = persona name)
# shareable persona bundle: zip with S₀ + meta + eval scorecard
curl -OJ http://127.0.0.1:8000/v1/personas/neko-1.5b/bundle
curl -X POST http://127.0.0.1:8000/v1/personas/import_bundle \
     --data-binary @neko-1.5b.persona.zip        # registers live, no restart
```

Training extras: `--batch-size` is true batching (S₀ expanded along the batch
dim); `--val-frac/--eval-every` keep `s0.best.pt` by held-out loss;
`--resume` restores `optimizer.pt` to continue a run; `--init-from/--train-layers`
do warm start and layer-masked inheritance.

## WebUI

Zero frontend dependencies — FastAPI serves the static files in `web/`:

- **Chat**: per-token SSE streaming, session history list in the sidebar
  (switch / delete / restore full conversation), persona hot-swap dropdown in the
  top bar, per-reply latency and memory stats. A degeneration guard rolls the
  session state back when a reply collapses into repetition, so a bad generation
  never poisons later turns.
- **State monitor**: a 🧬 toggle in the top bar expands a 24-layer state strip —
  bar height = per-layer state norm, color = cosine anchoring to the persona's S₀.
  Watch the anchoring decay to ~0 within two turns while the persona stays intact,
  and flash red when the degeneration guard rolls back.
- **Persona mixer**: an α-slider that composes two S₀ states into a live persona —
  a hands-on reproduction of the phase-transition experiment.
- **Training**: pick a dataset from `data/`, run S₀ training in a background thread
  with a live progress bar; the result auto-registers as a new persona.

## Research

Ten controlled studies on what the initial state can and cannot do. Every study is
one command to reproduce, with raw JSON artifacts committed next to its report.

| Study | One-line finding | Report |
|---|---|---|
| What S₀ bakes vs cannot | style 12%→100%, unprompted translation 100% — but facts ≤13% (RAG-oracle 98%): **S₀ is a behavior prior, not a knowledge store** | [compressed-memory](docs/compressed-memory.md) |
| S₀ vs LoRA vs system prompt | all inject style (100/100/80%); deep injection overrides general ability; cost: 13.7ms persona *registration* (2.6–5.9ms per swap) vs 3GB-per-persona vs 1731-token prefix | [three_way.json](docs/three_way.json) |
| Persona anatomy | task mode lives in the front third of layers, style is late-layer and distributed; **a persona ≈ 3–4 dims per head** → rank-4 factors are 7.9× smaller, behaviorally lossless | [persona-anatomy](docs/persona-anatomy.md) |
| Mixing (arithmetic) | two S₀s do **not** blend smoothly. At 1.5B: two-transition phase diagram with a narrow coexistence window (contra State Soup's smooth Mamba results); at 0.4B: α=0.5 is a valley where both capabilities collapse (25%/12%) — coexistence is a capacity effect. Both rounds re-run under a per-probe fresh-session protocol after their original results turned out to be session-echo artefacts | [state-arithmetic](docs/state-arithmetic.md) · [2](docs/state-arithmetic2.md) |
| Inheritance (training-based composition) | warm-start + task data: task 100%, donor style 0% — even with the donor's subspace frozen bit-exact: **front layers select behavior** | [persona-inheritance](docs/persona-inheritance.md) |
| Phase diagram | coexistence window α≈[0.55,0.65] is per-prompt attractor selection; geometry smooth while behavior jumps; first exchange locks the session's phase | [phase-transition](docs/phase-transition.md) |
| Low-rank surgery | removal = factory reset (k ≥ 2, either direction; k=1 leaves 12.5%/25% residue); injection/scaling = phase navigation; the coexistence knife edge survives no edit | [state-editing](docs/state-editing.md) |
| Data scaling | 50 pairs × 200 steps suffice for style; the real curve is the **capability cliff** — general ability dies with style formation at every data size | [scaling](docs/scaling.md) |
| Long-session stability | 60 turns grow the state norm only ×1.20 (28.8→34.7) with zero degeneration and no spikes; SANE's 100M-token norm-explosion regime is four orders of magnitude away, so their tanh compression is a contrast, not a requirement | [longconv-norm-trace](docs/longconv-norm-trace.md) |
| Attractor seeding | a hidden seed exchange deterministically locks style (33%→100%); auto-seeds are unreliable and the task attractor cannot be seeded | [attractor-seeding](docs/attractor-seeding.md) |

**The phase diagram** (study centerpiece): interpolating between the catgirl and
translator S₀s, behavior holds in a pure style phase for α ≥ 0.65, collapses to a
pure task phase for α ≤ 0.5, and between them sits a narrow coexistence window
(α=0.6: 87.5% style + 75% translation). Geometry to the endpoints stays near-linear
while behavior jumps twice — **behavior is attractor selection, not a linear function
of S₀ geometry**. Within a session, the first exchange locks the phase; no edit,
blend or seed keeps the coexistence knife edge alive.

**Surgery** (the interventional validation): removing either persona's top-k singular
subspace from the mixture (k ≥ 2, either direction) resets behavior to the base model
(the trained-state signal is deleted as a whole, not decomposed; at k=1 a 12.5% style /
25% task residue survives), while an injection at cos 0.92 to the target S₀ (0.99 to the
mixture) flips behavior entirely into the target attractor. Operators in
`src/stateswap/editing.py`.

## Repository layout

```
src/stateswap/
  lightning.py   default RWKV Lightning CUDA backend (`rwkv_lighting_cuda` HTTP + `rwkv_state_tune` trainer)
  pth_io.py      zero-PyTorch `.pt`/`.pth` reader (fp32/int8/rank4/Lightning) & uncompressed `.pth` writer
  common.py      backend-agnostic serving constants, prompt formatting, degeneration guard
  convert.py     [fla] BlinkDL .pth → fla/HF weight mapping (adapted from fla's converter)
  tokenizer.py   RWKV World vocab: byte trie + greedy longest match, incremental UTF-8
  data.py        JSON/JSONL dataset loading, segmented tokenization, multi-turn chain packing
  s0.py          [fla] S0 container, payload loading (fp32/int8/rank4/Lightning), injection into fla Cache
  train.py       [fla] PyTorch training loop (NaN guards, multi-turn chains, warm start, layer masks)
  engine.py      [fla] PyTorch persona registry, session caches, hot-swap, seeding, streaming generation
  safety.py      persona name validation, path containment (`safe_join`), RFC 5987 headers
  arithmetic.py  S0 interpolation / addition / subtraction operators (works on both NumPy & PyTorch)
  editing.py     low-rank directional editing: subspace removal / injection / rank-k
  quant.py       S0 int8 quantization (per layer-head scales)
  lowrank.py     S0 rank-k SVD factorization (persona ≈ 3-4 dims per head)
  bench.py       style hit-rate / swap latency / O(1)-vs-O(T) comparison
  benchsuite.py  StateBench: style / knowledge / capability-retention evaluation
  factory.py     persona factory: card → LLM corpus → train → eval gate → live registration
  server.py      FastAPI: OpenAI-compatible API + sessions + WebUI hosting (zero-PyTorch default)
  chat.py        terminal REPL (Lightning default, `--backend fla` optional)
  cli.py         `stateswap` command entry
tools/ci/        PyInstaller standalone Release builder & idempotent GitHub Release publisher
web/             dependency-free HTML/CSS/JS frontend (chat WebUI + Transformer/RWKV visualizers)
persona_cards/   persona cards (factory input: description + style markers + seed dialogs + topics)
tests/           pytest suite (tokenizer, masking, editing, sampling, HTTP guardrails, S0 gradients)
docs/            research/ops reports + raw JSON artifacts per study + tutorial + primer + images
scripts/         one-off runners: probes per study, model conversion, data prep, smoke tests
vendor/          upstream converter + BlinkDL reference + vocab (provenance in NOTICE)
data/            training corpora (see NOTICE for licenses and provenance)
```

## Roadmap

Done: the state-science research arc ([Research](#research)) · O(1) serving with hot-swap ·
batched decode (6.29×) · int8/rank-4 compression · persona factory · attractor seeding ·
WebUI with live state monitor.

Recently completed:

- [x] **3-tier phase sweep** — 0.1B / 0.4B / 1.5B, all personas retrained with the
  fixed tokenizer pipeline; the mixing regime turns out **not** to be monotone in
  state size (smooth handover → collapse → coexistence)
- [x] **Layer-masked / soft subspace removal** — task modes are locally excisable
  (L16–23 removal keeps task at 62% vs 0% uniform), style is not
  ([docs/state-editing.md](docs/state-editing.md))
- [x] **HTTP-layer tests** — `tests/test_server.py` covers the 21 endpoints'
  guard rails (name/path validation, zip size *and* ratio limits, RFC 5987
  headers, request-param bounds, OpenAI error/`finish_reason` shapes) against a
  fake engine, no model load; each guard was mutation-tested (remove it, the
  test fails).
- [x] **WebUI exposure for seeding** — the session dialog has a 🌱 seed-lock
  toggle wired to the session API

## Acknowledgements

Matches the provenance in [NOTICE.md](NOTICE.md):

| Project | License | Role |
|---|---|---|
| [Preen](https://github.com/No-22-Github/Preen) | Apache-2.0 | Direct inspiration — RWKV-7 state tuning on Mac/MLX; its theory guide and engineering docs seeded this project. stateswap is an independent NVIDIA/Windows implementation plus a serving layer |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | MIT | RWKV7 Triton kernels and modeling code; the `vendor/` weight converter is adapted from theirs |
| [RWKV-LM](https://github.com/BlinkDL/RWKV-LM) | Apache-2.0 | BlinkDL's RWKV repo — architecture reference, World base weights, World vocabulary |
| [ModelScope RWKV mirror](https://modelscope.cn/models/RWKV/rwkv-7-world) | Apache-2.0 | GFW-friendly download path for the World weights |
| [NekoQA-10K](https://huggingface.co/datasets/liumindmind/NekoQA-10K) | Apache-2.0 | Catgirl QA dataset (smoke subset shipped via the Preen repository) |
| [kxdw2580/catgirl-datasets](https://modelscope.cn/datasets/kxdw2580/catgirl-datasets) | Apache-2.0 | Extended catgirl corpus, cleaned and merged into `data/neko_corpus_full.json` |
| WMT newstest 18/19/20 (ModelScope `iic/WMT-…`) | eval data, see NOTICE | zh→en parallel sentences for the translation persona |
| [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | HF model loading path (`AutoModelForCausalLM`) |
| [triton-windows](https://github.com/woct0rdho/triton-windows) | MIT | Windows Triton wheels for the Blackwell sm_120 kernels |
| [FastAPI](https://github.com/fastapi/fastapi) / [uvicorn](https://github.com/encode/uvicorn) | MIT / BSD-3 | API framework and ASGI server + static WebUI hosting |

**Derived project:** [MemoPet](https://github.com/Nice0o0/memopet) — a virtual
pet whose brain is the same RWKV-7 recurrent state (save / fork / dream / time
travel built on this repo's S₀ and payload tooling).

## License

Released under the [MIT License](LICENSE).

```
Copyright 2026 Nice (https://github.com/Nice0o0/stateswap)
```

Dependencies and referenced projects are licensed by their own upstreams —
flash-linear-attention (MIT), RWKV-LM & World weights (Apache-2.0), the NekoQA-10K
and catgirl datasets (Apache-2.0), the WMT newstest evaluation sets (see
[NOTICE.md](NOTICE.md)) for full provenance.
