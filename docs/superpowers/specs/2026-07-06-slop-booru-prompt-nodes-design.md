# LD ComfyUI Prompt Nodes — Design Spec

## Objective
Build a ComfyUI custom-node pack that exposes two prompt-generation tools as native nodes:

1. **Booru Prompt Generator** — a small, self-contained PyTorch transformer that emits Danbooru-style tag prompts.
2. **SlopPrompt** — a Qwen3.5 4B fine-tune for converting prompts between tags, short phrases, long descriptions, and JSON.

Both nodes must support auto-downloading their model weights, provide reasonable defaults, and be customizable through the ComfyUI UI.

## Project Context
- Fresh repo under `ComfyUI/custom_nodes/LD-ComfyUI-Prompt-Nodes`.
- Neighboring nodes use the classic ComfyUI registration pattern: `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`, and a small `__init__.py` loader.
- Models live in ComfyUI’s `models/` tree (e.g., `models/LLM/`). We will store:
  - Booru model in `models/LLM/LD-BooruPromptGenerator/`
  - SlopPrompt GGUF in `models/LLM/LD-SlopPrompt/`
  - SlopPrompt HF Transformers in `models/LLM/LD-SlopPrompt-HF/SlopPrompt-v5/`
- We will follow `ComfyUI-Sulphur-PromptEnhancer` patterns for model discovery and `llama-cpp-python` GGUF inference.

## Sources of Truth
- BooruPromptGenerator: https://huggingface.co/LoliRimuru/BooruPromptGenerator
  - `model.py`, `inference.py`, `config.json`, `vocab.json`, `counts.json`, `mutex.json`, `model.safetensors`
- SlopPrompt: https://huggingface.co/LoliRimuru/SlopPrompt
  - `SlopPrompt-v5-Q8_0.gguf` (recommended for ComfyUI)
  - 11 conversion modes with specific system prompts.

## Architecture

### Package Layout
```
LD-ComfyUI-Prompt-Nodes/
├── __init__.py                # ComfyUI entry point, module loader
├── requirements.txt           # Python deps
├── pyproject.toml             # ComfyUI registry metadata
├── README.md                  # Usage + install instructions
├── download.py                # HF hub download helpers
├── booru_generator.py         # Booru node + embedded model code
├── slop_prompt.py             # SlopPrompt node + dispatch logic
└── slop_transformers.py       # SlopPrompt transformers backend
```

The layout is flat because ComfyUI's `importlib` loader does not load custom-node submodules as part of a real package, so relative imports between nested directories are unreliable. Flat modules plus `sys.path.insert(0, NODE_DIR)` matches the proven pattern used by neighboring nodes.

### Components

#### 1. Download Utility (`download.py`)
- `ensure_booru_files()` — download Booru model files.
- `ensure_slop_model(variant)` — download the requested GGUF.
- `ensure_slop_transformers_model()` — download the HF Transformers release.
- Skip files that already exist with matching size.
- Fail gracefully with actionable messages if downloads fail.

#### 2. Booru Node (`booru_generator.py`)
Embed the upstream `model.py` code (it is explicitly self-contained) so the node has no external dependency beyond `torch`, `numpy`, `safetensors`.

Inputs:
- `mode` (Combo): `Empirical`, `Diverse`, `Custom alpha`
- `alpha` (Float, 0–1): only used when mode is `Custom alpha`
- `count` (Int, 1–100): number of prompts to generate
- `length` (Int, 1–128): target tags per prompt
- `rating` (Combo): `g`, `s`, `q`, `e`
- `anchor` (String): comma-separated required tags
- `blacklist` (String): comma-separated forbidden tags
- `min_prob` (Float): minimum raw model probability
- `temperature` (Float): sampling temperature
- `top_k` (Int): top-k sampling (0 = off)
- `top_p` (Float): nucleus sampling (1.0 = off)
- `distribution_weight` (Float): strength of empirical/diverse bias
- `seed` (Int): -1 for random
- `keep_model_loaded` (Boolean)

Outputs:
- `PROMPTS` (STRING): newline-separated prompts
- `PROMPT_LIST` (STRING): JSON-encoded list of prompt lists for downstream parsing if desired

Implementation notes:
- Model cached per device; unloaded only if `keep_model_loaded=False`.
- Device chosen automatically: CUDA > MPS > CPU.
- Unknown anchor/blacklist tags are ignored, matching upstream behavior.

#### 3. SlopPrompt Node (`slop_prompt.py`)
Supports two backends:
- **llama.cpp (GGUF)**: fast, low VRAM, but requires a CUDA-capable `llama-cpp-python` build.
- **transformers (HF)**: loads `SlopPrompt-v5` via `transformers` + `accelerate`; guaranteed CUDA through PyTorch.

The `backend` input selects between them. `auto` uses llama.cpp when it reports GPU offload support, otherwise falls back to transformers so CUDA users always get GPU inference.

Inputs additionally include `backend`, `precision` (bfloat16/float16/fp8/float32, transformers only), `n_gpu_layers`, and `device`.

Inputs:
- `model_name` (Combo): discovered GGUF files in `models/LLM/LD-SlopPrompt/` plus an auto-download default
- `conversion_mode` (Combo): the 11 trained modes
- `input_text` (STRING, multiline)
- `max_tokens` (Int, 64–4096)
- `min_tokens` (Int, 0–1024)
- `temperature` (Float)
- `top_p` (Float)
- `top_k` (Int)
- `repetition_penalty` (Float)
- `no_repeat_ngram_size` (Int)
- `seed` (Int)
- `device` (Combo): `auto`, `cuda`, `cpu`
- `keep_model_loaded` (Boolean)

Outputs:
- `OUTPUT_TEXT` (STRING)
- `OUTPUT_MODE` (STRING): echo of the selected mode for workflow clarity

System prompts are hard-coded to match the upstream README exactly.

#### 4. Registration (`__init__.py`)
Discovers `.py` files in the package root and registers their `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`, skipping `download.py` and `__init__.py`. `slop_transformers.py` has no node mappings; it is imported as a helper. Provides `WEB_DIRECTORY` for any future JS.

## Error Handling
- Missing model files trigger auto-download on first use (with a UI/console message).
- If download fails, raise a clear `RuntimeError` explaining how to manually place files.
- Invalid anchor/blacklist tags are silently ignored (upstream behavior).
- If no valid tags can be sampled, return an empty/placeholder string and log a warning.

## Testing Plan
1. Install package in-place and verify ComfyUI loads the nodes without errors.
2. Run Booru node with default parameters and inspect output tags.
3. Run SlopPrompt node in a few modes and verify output format matches the mode (e.g., `tags -> short` produces a short phrase).
4. Confirm `keep_model_loaded=False` frees VRAM/RAM.
5. Verify auto-download populates model directories.

## Defaults
- Booru: Empirical, length 30, count 1, rating g, temperature 1.0, top_k 0, top_p 1.0, distribution_weight 0.5.
- SlopPrompt: `tags_hallucination -> long`, 512 max tokens, temperature 0.7, top_p 0.9, repetition_penalty 1.05. Backend defaults to `auto`; on CUDA systems without llama.cpp GPU offload support it defaults to `transformers`.

## Future Extensions (out of scope)
- Batch image input for SlopPrompt vision mode.
- Additional SlopPrompt model variants (BF16 folder via transformers).
- Custom system-prompt override beyond the 11 presets.
