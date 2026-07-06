"""SlopPrompt node.

Uses a GGUF build of LoliRimuru/SlopPrompt-v5 and llama-cpp-python for inference.
"""

import gc
from pathlib import Path
from typing import Optional

import torch

from download import discover_slop_models, ensure_slop_model


# ---------------------------------------------------------------------------
# System prompts from the upstream README
# ---------------------------------------------------------------------------

_BASE_PREFIX = (
    "You are a prompt enhancer for AI image generation. "
    "Do not include real names of characters, artists, sources, or copyrights in your output. "
    "Use generic descriptions instead."
)

_SLOP_MODES = {
    "tags -> long": (
        "You are given a list of Danbooru tags describing an image. "
        "Write a detailed, descriptive paragraph that captures the full scene, characters, clothing, pose, and atmosphere."
    ),
    "tags -> short": (
        "You are given a list of Danbooru tags describing an image. "
        "Write a single short natural-language phrase that summarizes the image."
    ),
    "tags -> json": (
        "You are given a list of Danbooru tags describing an image. "
        "Convert them into the structured JSON format shown in the reference."
    ),
    "tags_hallucination -> long": (
        "You are given a partial, incomplete list of Danbooru tags. "
        "Reconstruct and enhance the missing details, then write a detailed, descriptive paragraph."
    ),
    "tags_hallucination -> short": (
        "You are given a partial, incomplete list of Danbooru tags. "
        "Reconstruct the scene and write a single short natural-language phrase."
    ),
    "tags_hallucination -> json": (
        "You are given a partial, incomplete list of Danbooru tags. "
        "Reconstruct the missing details and format the result as the structured JSON shown in the reference."
    ),
    "long -> json": (
        "You are given a descriptive paragraph about an image. "
        "Convert it into the structured JSON format shown in the reference."
    ),
    "json -> long": (
        "You are given a structured JSON description of an image. "
        "Write it out as a detailed, descriptive paragraph."
    ),
    "long -> short": (
        "You are given a descriptive paragraph about an image. "
        "Summarize it into a single short natural-language phrase."
    ),
    "json -> short": (
        "You are given a structured JSON description of an image. "
        "Summarize it into a single short natural-language phrase."
    ),
    "short -> long": (
        "You are given a short phrase describing an image. "
        "Expand it into a detailed, descriptive paragraph."
    ),
}


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

class _SlopModelCache:
    def __init__(self):
        self.llm = None
        self.signature: Optional[str] = None

    def load(self, model_path: Path, device: str, n_ctx: int = 4096) -> object:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "[LD-SlopPrompt] llama-cpp-python is not installed. "
                "Install it with: pip install llama-cpp-python"
            ) from e

        signature = f"{model_path}:{device}:{n_ctx}"
        if self.llm is not None and self.signature == signature:
            return self.llm

        self.clear()

        n_gpu_layers = -1 if device == "cuda" else 0
        print(f"[LD-SlopPrompt] Loading {model_path.name} (device={device}, gpu_layers={n_gpu_layers})")
        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_batch=2048,
            verbose=False,
        )
        self.signature = signature
        print("[LD-SlopPrompt] Model loaded")
        return self.llm

    def clear(self):
        if self.llm is not None:
            try:
                self.llm.close()
            except Exception as e:
                print(f"[LD-SlopPrompt] Error closing model: {e}")
            finally:
                self.llm = None
        self.signature = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_SLOP_CACHE = _SlopModelCache()


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------

class SlopPrompt:
    """Enhance/convert prompts with the SlopPrompt-v5 model."""

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("OUTPUT_TEXT", "OUTPUT_MODE")
    FUNCTION = "convert"
    CATEGORY = "LD Prompt Nodes/SlopPrompt"
    TITLE = "SlopPrompt"

    @classmethod
    def INPUT_TYPES(cls):
        models = discover_slop_models()
        model_keys = sorted(models.keys()) if models else ["SlopPrompt-v5-Q8_0.gguf"]
        default_model = model_keys[0]

        return {
            "required": {
                "model_name": (model_keys, {"default": default_model, "tooltip": "GGUF model file. Auto-downloaded if missing."}),
                "conversion_mode": (list(_SLOP_MODES.keys()), {"default": "tags_hallucination -> long", "tooltip": "Conversion direction."}),
                "input_text": ("STRING", {"default": "", "multiline": True, "tooltip": "Input prompt to convert/enhance."}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 8192, "tooltip": "Maximum number of tokens to generate."}),
                "min_tokens": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "Minimum number of tokens. 0 disables."}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Sampling temperature."}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Nucleus/top-p sampling."}),
                "top_k": ("INT", {"default": 0, "min": 0, "max": 200, "tooltip": "Top-k sampling. 0 disables."}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.5, "max": 2.0, "step": 0.01, "tooltip": "Penalty for repeating tokens."}),
                "no_repeat_ngram_size": ("INT", {"default": 5, "min": 0, "max": 20, "tooltip": "N-gram blocking. Ignored if llama-cpp-python does not support it."}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1, "tooltip": "Random seed."}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto", "tooltip": "Device for llama.cpp inference."}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the model in memory between executions."}),
            },
        }

    @staticmethod
    def _pick_device(device_choice: str) -> str:
        if device_choice == "auto":
            if torch.cuda.is_available():
                return "cuda"
            return "cpu"
        if device_choice == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def _build_messages(conversion_mode: str, input_text: str) -> list[dict]:
        system = _BASE_PREFIX + "\n\n" + _SLOP_MODES[conversion_mode]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": input_text.strip()},
        ]

    def convert(
        self,
        model_name: str,
        conversion_mode: str,
        input_text: str,
        max_tokens: int,
        min_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        seed: int,
        device: str,
        keep_model_loaded: bool,
    ):
        models = discover_slop_models()
        if model_name not in models:
            print(f"[LD-SlopPrompt] Model '{model_name}' not found locally, attempting auto-download...")
            model_path = ensure_slop_model(model_name)
        else:
            model_path = models[model_name]

        device = self._pick_device(device)
        llm = _SLOP_CACHE.load(model_path, device)

        messages = self._build_messages(conversion_mode, input_text)

        generation_kwargs = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repeat_penalty": float(repetition_penalty),
            "seed": int(seed),
        }
        if min_tokens > 0:
            generation_kwargs["min_tokens"] = int(min_tokens)
        # no_repeat_ngram_size is supported by some llama-cpp-python builds but not all;
        # only pass it if the installed build accepts it.
        if no_repeat_ngram_size > 0:
            import inspect
            sig = inspect.signature(llm.create_chat_completion)
            if "no_repeat_ngram_size" in sig.parameters:
                generation_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
            else:
                print("[LD-SlopPrompt] no_repeat_ngram_size not supported by installed llama-cpp-python, ignoring")

        print(f"[LD-SlopPrompt] Generating ({conversion_mode}, seed={seed}, max_tokens={max_tokens})...")
        result = llm.create_chat_completion(**generation_kwargs)
        output = result["choices"][0]["message"]["content"] or ""
        output = output.strip()

        print(f"[LD-SlopPrompt] Output ({len(output)} chars): {output[:100]}...")

        if not keep_model_loaded:
            _SLOP_CACHE.clear()

        return (output, conversion_mode)


NODE_CLASS_MAPPINGS = {
    "SlopPrompt": SlopPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SlopPrompt": "SlopPrompt",
}
