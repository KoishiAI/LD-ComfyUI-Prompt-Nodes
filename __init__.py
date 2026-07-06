"""
LD ComfyUI Prompt Nodes
Native ComfyUI nodes for SlopPrompt and Booru tag prompt generation.
"""

import importlib.util
import os
import sys

NODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NODE_DIR)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"


def _load_module(file_path: str):
    module_name = os.path.basename(file_path)[:-3]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_directory(directory: str, skip_names: set[str] = None):
    if not os.path.isdir(directory):
        return
    skip_names = skip_names or set()
    for file in sorted(os.listdir(directory)):
        if not file.endswith(".py") or file.startswith("_"):
            continue
        module_name = file[:-3]
        if module_name in skip_names:
            continue
        file_path = os.path.join(directory, file)
        try:
            module = _load_module(file_path)
            if hasattr(module, "NODE_CLASS_MAPPINGS"):
                NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
            if hasattr(module, "NODE_DISPLAY_NAME_MAPPINGS"):
                NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)
        except Exception as e:
            print(f"[LD-PromptNodes] Error loading {file}: {e}")


_load_directory(NODE_DIR, skip_names={"download", os.path.basename(__file__)[:-3]})

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
