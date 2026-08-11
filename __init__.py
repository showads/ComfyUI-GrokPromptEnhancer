"""
ComfyUI-GrokPromptEnhancer
Custom nodes that use the xAI Grok API to enhance prompts from a text brief + optional reference images.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
