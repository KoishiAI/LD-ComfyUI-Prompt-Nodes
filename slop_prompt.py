"""SlopPrompt node.

Supports two backends:
- llama.cpp (GGUF): fast, low VRAM, but requires a CUDA-capable llama-cpp-python build.
- transformers (HF): uses PyTorch / accelerate, guaranteed CUDA when a GPU is present.

The "auto" backend picks transformers when CUDA is available but llama.cpp does not
report GPU offload support, otherwise it uses llama.cpp.
"""

import gc
import inspect
from pathlib import Path
from typing import Optional

import torch

from download import (
    discover_slop_hf_models,
    discover_slop_models,
    ensure_slop_model,
    ensure_slop_transformers_model,
)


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
# llama.cpp backend
# ---------------------------------------------------------------------------

class _SlopLlamaCache:
    def __init__(self):
        self.llm = None
        self.signature: Optional[str] = None

    def load(self, model_path: Path, device: str, n_ctx: int, n_gpu_layers: int) -> object:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "[LD-SlopPrompt] llama-cpp-python is not installed. "
                "Install it with: pip install llama-cpp-python"
            ) from e

        signature = f"{model_path}:{device}:{n_ctx}:{n_gpu_layers}"
        if self.llm is not None and self.signature == signature:
            return self.llm

        self.clear()

        n_gpu_layers = n_gpu_layers if n_gpu_layers is not None else (-1 if device == "cuda" else 0)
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


_SLOP_LLAMA_CACHE = _SlopLlamaCache()


def _llama_cpp_supports_gpu_offload() -> bool:
    """Return True if the installed llama-cpp-python build supports GPU offloading."""
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return False


def _run_llama_cpp(
    model_path: Path,
    messages: list[dict],
    max_tokens: int,
    min_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    seed: int,
    device: str,
    n_gpu_layers: int,
    keep_model_loaded: bool,
) -> str:
    device = _pick_device(device)
    if device == "cuda" and n_gpu_layers != 0 and not _llama_cpp_supports_gpu_offload():
        try:
            from install_llama_cpp import format_install_command
            install_cmd = format_install_command()
        except Exception:
            install_cmd = (
                "CMAKE_ARGS='-DGGML_CUDA=on' pip install --force-reinstall --no-cache-dir llama-cpp-python"
            )
        print(
            "[LD-SlopPrompt] WARNING: llama-cpp-python reports no GPU offload support. "
            "Generation will be very slow.\n"
            "[LD-SlopPrompt] To fix, run:\n"
            f"  {install_cmd}\n"
            "[LD-SlopPrompt] Or select backend='transformers' for PyTorch CUDA inference."
        )

    llm = _SLOP_LLAMA_CACHE.load(model_path, device, n_ctx=4096, n_gpu_layers=n_gpu_layers)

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
    if no_repeat_ngram_size > 0:
        sig = inspect.signature(llm.create_chat_completion)
        if "no_repeat_ngram_size" in sig.parameters:
            generation_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
        else:
            print("[LD-SlopPrompt] no_repeat_ngram_size not supported by installed llama-cpp-python, ignoring")

    print(f"[LD-SlopPrompt] Generating (llama.cpp, seed={seed}, max_tokens={max_tokens})...")
    result = llm.create_chat_completion(**generation_kwargs)
    output = result["choices"][0]["message"]["content"] or ""

    if not keep_model_loaded:
        _SLOP_LLAMA_CACHE.clear()

    return output.strip()


# ---------------------------------------------------------------------------
# transformers backend
# ---------------------------------------------------------------------------

from slop_transformers import convert as _run_transformers


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------

def _pick_device(device_choice: str) -> str:
    if device_choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device_choice == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _build_messages(conversion_mode: str, input_text: str) -> list[dict]:
    system = _BASE_PREFIX + "\n\n" + _SLOP_MODES[conversion_mode]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": input_text.strip()},
    ]


def _resolve_backend(backend: str) -> str:
    """Resolve 'auto' backend to a concrete implementation."""
    if backend != "auto":
        return backend

    if not torch.cuda.is_available():
        return "llama.cpp"

    if _llama_cpp_supports_gpu_offload():
        return "llama.cpp"

    try:
        import transformers
        import accelerate
        return "transformers"
    except Exception:
        return "llama.cpp"


class SlopPrompt:
    """Enhance/convert prompts with the SlopPrompt-v5 model."""

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("OUTPUT_TEXT", "OUTPUT_MODE")
    FUNCTION = "convert"
    CATEGORY = "LD Prompt Nodes/SlopPrompt"
    TITLE = "SlopPrompt"

    @classmethod
    def INPUT_TYPES(cls):
        gguf_models = discover_slop_models()
        hf_models = discover_slop_hf_models()

        all_model_keys = sorted(set(list(gguf_models.keys()) + list(hf_models.keys())))
        if not all_model_keys:
            all_model_keys = ["SlopPrompt-v5-Q8_0.gguf", "SlopPrompt-v5"]

        backend_default = "auto"
        if torch.cuda.is_available() and not _llama_cpp_supports_gpu_offload():
            try:
                import transformers
                import accelerate
                backend_default = "transformers"
            except Exception:
                pass

        if backend_default == "transformers":
            default_model = "SlopPrompt-v5" if "SlopPrompt-v5" in all_model_keys else all_model_keys[0]
        else:
            default_model = "SlopPrompt-v5-Q8_0.gguf" if "SlopPrompt-v5-Q8_0.gguf" in all_model_keys else all_model_keys[0]

        return {
            "required": {
                "model_name": (all_model_keys, {"default": default_model, "tooltip": "Model file. GGUF for llama.cpp, HF folder name for transformers. Auto-downloaded if missing."}),
                "conversion_mode": (list(_SLOP_MODES.keys()), {"default": "tags_hallucination -> long", "tooltip": "Conversion direction."}),
                "input_text": ("STRING", {"default": "", "multiline": True, "tooltip": "Input prompt to convert/enhance."}),
                "max_tokens": ("INT", {"default": 8192, "min": 64, "max": 8192, "tooltip": "Maximum number of tokens to generate."}),
                "min_tokens": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "Minimum number of tokens. 0 disables."}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Sampling temperature."}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Nucleus/top-p sampling."}),
                "top_k": ("INT", {"default": 0, "min": 0, "max": 200, "tooltip": "Top-k sampling. 0 disables."}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.5, "max": 2.0, "step": 0.01, "tooltip": "Penalty for repeating tokens."}),
                "no_repeat_ngram_size": ("INT", {"default": 5, "min": 0, "max": 20, "tooltip": "N-gram blocking. Ignored if llama-cpp-python does not support it."}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1, "tooltip": "Random seed."}),
                "backend": (["auto", "llama.cpp", "transformers"], {"default": backend_default, "tooltip": "Inference backend. Auto picks transformers when CUDA is available but llama.cpp lacks GPU offload."}),
                "precision": (["bfloat16", "float16", "fp8", "float32"], {"default": "bfloat16", "tooltip": "Transformers model precision. Only used when backend=transformers. fp8 requires PyTorch 2.6+ and a recent NVIDIA GPU (Ada/Blackwell)."}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto", "tooltip": "Device for llama.cpp inference (transformers uses device_map=auto)."}),
                "n_gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200, "tooltip": "llama.cpp GPU layers. -1 = all. 0 = CPU."}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the model in memory between executions."}),
            },
        }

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
        backend: str,
        precision: str,
        device: str,
        n_gpu_layers: int,
        keep_model_loaded: bool,
    ):
        resolved_backend = _resolve_backend(backend)
        print(f"[LD-SlopPrompt] Using backend: {resolved_backend}")

        messages = _build_messages(conversion_mode, input_text)

        if resolved_backend == "transformers":
            hf_models = discover_slop_hf_models()
            if model_name not in hf_models:
                fallback = "SlopPrompt-v5"
                if model_name != fallback:
                    print(f"[LD-SlopPrompt] HF model '{model_name}' not available; using fallback '{fallback}'.")
                    model_name = fallback
                if model_name not in hf_models:
                    print(f"[LD-SlopPrompt] Downloading HF model '{model_name}'...")
                    model_path = ensure_slop_transformers_model(subfolder=model_name)
                else:
                    model_path = hf_models[model_name]
            else:
                model_path = hf_models[model_name]

            output = _run_transformers(
                model_path=model_path,
                messages=messages,
                max_new_tokens=max_tokens,
                min_new_tokens=min_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                seed=seed,
                precision=precision,
                keep_model_loaded=keep_model_loaded,
            )
        else:
            gguf_models = discover_slop_models()
            if model_name not in gguf_models:
                fallback = "SlopPrompt-v5-Q8_0.gguf"
                if model_name != fallback:
                    print(f"[LD-SlopPrompt] GGUF model '{model_name}' not available; using fallback '{fallback}'.")
                    model_name = fallback
                if model_name not in gguf_models:
                    print(f"[LD-SlopPrompt] Downloading GGUF model '{model_name}'...")
                    model_path = ensure_slop_model(model_name)
                else:
                    model_path = gguf_models[model_name]
            else:
                model_path = gguf_models[model_name]

            output = _run_llama_cpp(
                model_path=model_path,
                messages=messages,
                max_tokens=max_tokens,
                min_tokens=min_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                seed=seed,
                device=device,
                n_gpu_layers=n_gpu_layers,
                keep_model_loaded=keep_model_loaded,
            )

        print(f"[LD-SlopPrompt] Output ({len(output)} chars): {output[:100]}...")
        return (output, conversion_mode)


NODE_CLASS_MAPPINGS = {
    "SlopPrompt": SlopPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SlopPrompt": "SlopPrompt",
}
