"""SlopPrompt Transformers backend.

Loads the Hugging Face Transformers release of SlopPrompt-v5 and runs it via
transformers + accelerate, which gives guaranteed CUDA usage through PyTorch
when a GPU is available.
"""

import gc
from pathlib import Path
from typing import Optional

import torch

from download import ensure_slop_transformers_model


def _resolve_dtype(precision: str):
    precision = precision.lower()
    if precision == "bfloat16":
        return torch.bfloat16
    if precision == "float16":
        return torch.float16
    if precision == "float32":
        return torch.float32
    if precision in ("fp8", "float8_e4m3fn"):
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError(
                "[LD-SlopPrompt-HF] torch.float8_e4m3fn is not available. "
                "FP8 requires PyTorch 2.6+ and an Ada Lovelace/Blackwell-or-newer GPU."
            )
        return torch.float8_e4m3fn
    raise ValueError(f"[LD-SlopPrompt-HF] Unsupported precision: {precision}")


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

class _SlopHFCache:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.signature: Optional[str] = None

    def load(self, model_path: Path, precision: str = "bfloat16") -> tuple[object, object]:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                "[LD-SlopPrompt-HF] transformers is not installed. "
                "Install it with: pip install transformers accelerate"
            ) from e

        signature = f"{model_path}:{precision}"
        if self.model is not None and self.tokenizer is not None and self.signature == signature:
            return self.model, self.tokenizer

        self.clear()

        dtype = _resolve_dtype(precision)

        print(f"[LD-SlopPrompt-HF] Loading Transformers model from {model_path} (precision={precision})")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
        )

        # transformers 5.x renamed torch_dtype to dtype
        import transformers
        tf_version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kwarg = {"dtype": dtype} if tf_version >= (5, 0) else {"torch_dtype": dtype}

        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            device_map="auto",
            **dtype_kwarg,
        )
        self.signature = signature
        print("[LD-SlopPrompt-HF] Model loaded")
        return self.model, self.tokenizer

    def clear(self):
        if self.model is not None:
            try:
                del self.model
            except Exception as e:
                print(f"[LD-SlopPrompt-HF] Error deleting model: {e}")
            finally:
                self.model = None
        self.tokenizer = None
        self.signature = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_SLOP_HF_CACHE = _SlopHFCache()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def convert(
    model_path: Path,
    messages: list[dict],
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    precision: str,
    keep_model_loaded: bool,
) -> str:
    model, tokenizer = _SLOP_HF_CACHE.load(model_path, precision=precision)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    eos_ids = [tokenizer.eos_token_id]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    generation_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "repetition_penalty": float(repetition_penalty),
        "do_sample": float(temperature) > 0.0,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if min_new_tokens > 0:
        generation_kwargs["min_new_tokens"] = int(min_new_tokens)

    if seed is not None and seed >= 0:
        torch.manual_seed(int(seed))

    with torch.no_grad():
        outputs = model.generate(**inputs, **generation_kwargs)

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    if not keep_model_loaded:
        _SLOP_HF_CACHE.clear()

    return response.strip()


def supports_transformers() -> bool:
    """Return True if the transformers backend dependencies are available."""
    try:
        import transformers
        import accelerate
        return True
    except Exception:
        return False
