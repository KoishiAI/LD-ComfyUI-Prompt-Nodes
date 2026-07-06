# LD ComfyUI Prompt Nodes

Native ComfyUI nodes for **SlopPrompt** and **Booru** prompt generation.

- **Booru Prompt Generator** — small transformer that generates Danbooru-style tag prompts.
- **SlopPrompt** — Qwen3.5 4B fine-tune for converting prompts between tags, short phrases, long descriptions, and JSON.

Models are downloaded automatically on first use.

## Installation

1. Clone or copy this repository into `ComfyUI/custom_nodes/LD-ComfyUI-Prompt-Nodes`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or let ComfyUI-Manager install them automatically.

## Model Storage

Models are stored under `ComfyUI/models/LLM/`:

- `LD-BooruPromptGenerator/` — Booru model files (~65 MB)
- `LD-SlopPrompt/` — SlopPrompt GGUF files (~5.1 GB for Q8_0)

You can also place manually downloaded files there.

## Nodes

### Booru Prompt Generator

Generates tag prompts with controls for:

- Mode: Empirical, Diverse, or Custom alpha
- Prompt count and length
- Content rating (`g`, `s`, `q`, `e`)
- Anchor and blacklist tags
- Temperature, top-k, top-p
- Distribution bias weight
- Seed and VRAM keep/unload

Outputs:

- `PROMPTS` — newline-separated prompts
- `PROMPT_LIST` — JSON-encoded list of prompt lists

### SlopPrompt

Converts/enhances prompts using SlopPrompt-v5 GGUF with 11 conversion modes:

- `tags -> long`
- `tags -> short`
- `tags -> json`
- `tags_hallucination -> long`
- `tags_hallucination -> short`
- `tags_hallucination -> json`
- `long -> json`
- `json -> long`
- `long -> short`
- `json -> short`
- `short -> long`

Parameters mirror the upstream recommendations: temperature, top-p, top-k, repetition penalty, n-gram blocking, seed, device selection, and VRAM keep/unload.

Outputs:

- `OUTPUT_TEXT` — generated text
- `OUTPUT_MODE` — echo of selected conversion mode

## Notes

- First launch downloads models from Hugging Face. The SlopPrompt Q8_0 GGUF is ~5.1 GB.
- `no_repeat_ngram_size` is passed only when the installed `llama-cpp-python` build supports it; otherwise it is ignored and a console message is printed.
- The conversion mode is selected via the system prompt. Actual output formatting depends on the model and the GGUF chat template; tweak `temperature`, `top_p`, and `max_tokens` to steer results.
- You may see a harmless `n_ctx_seq < n_ctx_train` warning from llama.cpp; the node limits context to 4096 tokens to keep VRAM usage low.

## Credits

- BooruPromptGenerator: https://huggingface.co/LoliRimuru/BooruPromptGenerator
- SlopPrompt: https://huggingface.co/LoliRimuru/SlopPrompt
- BooruPromptRNG space: https://huggingface.co/spaces/LoliRimuru/BooruPromptRNG
