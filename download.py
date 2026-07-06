"""Model download helpers for LD Prompt Nodes."""

import os
from pathlib import Path


def _get_hf_hub():
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError as e:
        raise RuntimeError(
            "[LD-PromptNodes] huggingface_hub is not installed. "
            "Install it with: pip install huggingface_hub"
        ) from e


def _model_dir(name: str) -> Path:
    """Resolve the canonical model directory for a given node model.

    Uses ComfyUI's folder_paths if available, otherwise falls back to a
    directory next to the custom node.
    """
    try:
        import folder_paths
        base = Path(folder_paths.models_dir)
    except Exception:
        # Fallback: walk up from this file to find ComfyUI/models
        base = Path(__file__).resolve().parent.parent / "models"
    return base / "LLM" / name


def _download_file(repo_id: str, filename: str, local_dir: Path, repo_type: str = "model"):
    huggingface_hub = _get_hf_hub()
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[LD-PromptNodes] Downloading {repo_id}/{filename} -> {local_dir}")
    return huggingface_hub.hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        repo_type=repo_type,
    )


def ensure_booru_files(force: bool = False) -> Path:
    """Ensure the BooruPromptGenerator release files are present locally.

    Files are stored under ComfyUI/models/LLM/LD-BooruPromptGenerator/.
    """
    local_dir = _model_dir("LD-BooruPromptGenerator")
    required = {
        "config.json": "LoliRimuru/BooruPromptGenerator",
        "vocab.json": "LoliRimuru/BooruPromptGenerator",
        "counts.json": "LoliRimuru/BooruPromptGenerator",
        "mutex.json": "LoliRimuru/BooruPromptGenerator",
        "model.safetensors": "LoliRimuru/BooruPromptGenerator",
    }

    for filename, repo_id in required.items():
        dest = local_dir / filename
        if not force and dest.exists() and dest.stat().st_size > 0:
            continue
        _download_file(repo_id, filename, local_dir)

    return local_dir


def ensure_slop_model(variant: str = "SlopPrompt-v5-Q8_0.gguf", force: bool = False) -> Path:
    """Ensure the requested SlopPrompt GGUF is present locally.

    Files are stored under ComfyUI/models/LLM/LD-SlopPrompt/.
    """
    local_dir = _model_dir("LD-SlopPrompt")
    dest = local_dir / variant
    if not force and dest.exists() and dest.stat().st_size > 0:
        return dest
    _download_file("LoliRimuru/SlopPrompt", variant, local_dir)
    return dest


def ensure_slop_transformers_model(repo_id: str = "LoliRimuru/SlopPrompt", subfolder: str = "SlopPrompt-v5", force: bool = False) -> Path:
    """Ensure the SlopPrompt HF Transformers model is present locally.

    Files are stored under ComfyUI/models/LLM/LD-SlopPrompt-HF/SlopPrompt-v5/.
    """
    huggingface_hub = _get_hf_hub()
    local_dir = _model_dir("LD-SlopPrompt-HF") / subfolder
    required = [
        f"{subfolder}/config.json",
        f"{subfolder}/generation_config.json",
        f"{subfolder}/chat_template.jinja",
        f"{subfolder}/tokenizer_config.json",
        f"{subfolder}/tokenizer.json",
        f"{subfolder}/model.safetensors",
    ]

    all_exist = True
    for filename in required:
        dest = local_dir / Path(filename).name
        if not dest.exists() or dest.stat().st_size == 0:
            all_exist = False
            break

    if not force and all_exist:
        return local_dir

    print(f"[LD-PromptNodes] Downloading {repo_id}/{subfolder} -> {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)
    for filename in required:
        dest = local_dir / Path(filename).name
        if not force and dest.exists() and dest.stat().st_size > 0:
            continue
        huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir.parent),
            local_dir_use_symlinks=False,
        )

    return local_dir


def discover_slop_models() -> dict[str, Path]:
    """Scan LLM paths for locally available SlopPrompt GGUF models."""
    local_dir = _model_dir("LD-SlopPrompt")
    models: dict[str, Path] = {}
    if local_dir.exists():
        for gguf in sorted(local_dir.glob("*.gguf")):
            models[gguf.name] = gguf
    return models


def discover_slop_hf_models() -> dict[str, Path]:
    """Scan LLM paths for locally available SlopPrompt HF Transformers models."""
    local_dir = _model_dir("LD-SlopPrompt-HF")
    models: dict[str, Path] = {}
    if local_dir.exists():
        for config in sorted(local_dir.glob("*/config.json")):
            models[config.parent.name] = config.parent
    return models


def get_booru_dir() -> Path:
    """Return the canonical Booru model directory, downloading if necessary."""
    return ensure_booru_files()
