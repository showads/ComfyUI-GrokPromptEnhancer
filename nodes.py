"""
Grok Prompt Enhancer nodes for ComfyUI.

Uses the official xAI API (OpenAI-compatible) to turn a short creative brief
plus optional reference images into a high-quality, detailed prompt suitable
for image / video generation models.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    """Convert a single ComfyUI IMAGE tensor (H, W, C) in [0, 1] to PIL Image."""
    if image.ndim == 4:
        image = image[0]
    arr = (image.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return Image.fromarray(arr)


def _pil_to_base64_data_url(pil_img: Image.Image, format: str = "JPEG", quality: int = 90) -> str:
    """Encode a PIL image as a data URL for the xAI vision API."""
    buffer = io.BytesIO()
    save_kwargs = {}
    if format.upper() == "JPEG":
        save_kwargs["quality"] = quality
        # Ensure RGB
        if pil_img.mode in ("RGBA", "P"):
            pil_img = pil_img.convert("RGB")
    pil_img.save(buffer, format=format, **save_kwargs)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/jpeg" if format.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def _get_api_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if not key:
        key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "No xAI API key provided. "
            "Set the 'api_key' field on the node or the XAI_API_KEY environment variable."
        )
    # Allow users to paste "Bearer xai-..." by mistake
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    return key


DEFAULT_SYSTEM_PROMPT = """You are an expert prompt engineer for modern text-to-image and text-to-video models (Flux, SD3, SDXL, Grok Imagine, Kling, Luma, etc.).

Your job is to take a short creative brief and any reference images the user provides, then output a single, highly detailed, production-ready prompt.

Guidelines:
- Start with the main subject and action.
- Describe appearance, clothing, expression, pose, and important details precisely.
- Add environment, lighting, atmosphere, camera angle / lens, and style.
- Incorporate visual cues from the reference images (style, composition, colors, mood, specific objects) without copying them verbatim unless asked.
- Prefer natural language over long comma-separated tag lists, but include useful technical terms when they improve results (e.g. "shallow depth of field", "cinematic lighting", "85mm lens").
- Keep the prompt coherent and flowing — aim for 80–250 words unless the user asks otherwise.
- Do NOT wrap the prompt in quotes or markdown.
- Do NOT add explanations, notes, or alternative versions — output only the final prompt text.
"""


# ---------------------------------------------------------------------------
# Main node
# ---------------------------------------------------------------------------

class GrokPromptEnhancer:
    """
    Enhance a creative brief into a high-quality generation prompt using Grok,
    optionally conditioned on one or more reference images.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brief": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a cyberpunk street market at night",
                        "tooltip": "Your short creative brief or rough prompt idea.",
                    },
                ),
                "model": (
                    [
                        "grok-4.5",
                        "grok-4.3",
                        "grok-4",
                        "grok-4.20-non-reasoning",
                        "grok-4.20-reasoning",
                        "grok-2-vision-1212",
                    ],
                    {
                        "default": "grok-4.5",
                        "tooltip": "xAI model to use. Vision-capable models recommended when images are attached.",
                    },
                ),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_SYSTEM_PROMPT,
                        "tooltip": "System instructions that shape how Grok rewrites the prompt.",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "xAI API key (or leave empty and set XAI_API_KEY env var).",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                    },
                ),
                "max_tokens": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 4096,
                        "step": 64,
                    },
                ),
                "image_detail": (
                    ["auto", "low", "high"],
                    {
                        "default": "high",
                        "tooltip": "Vision detail level sent to the API.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = "xAI/Grok"
    DESCRIPTION = (
        "Uses the xAI Grok API to expand a short brief into a detailed generation prompt. "
        "Optionally condition on up to 4 reference images."
    )

    def enhance(
        self,
        brief: str,
        model: str,
        image_1: Optional[torch.Tensor] = None,
        image_2: Optional[torch.Tensor] = None,
        image_3: Optional[torch.Tensor] = None,
        image_4: Optional[torch.Tensor] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        api_key: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        image_detail: str = "high",
    ) -> Tuple[str]:
        if OpenAI is None:
            raise ImportError(
                "The 'openai' package is required. "
                "Install it with: pip install openai"
            )

        key = _get_api_key(api_key)
        client = OpenAI(
            api_key=key,
            base_url="https://api.x.ai/v1",
        )

        # Collect images (ComfyUI IMAGE is a batch tensor; we take each connected input)
        images: List[torch.Tensor] = []
        for img in (image_1, image_2, image_3, image_4):
            if img is not None:
                # Support batches: take first frame of each connected input for simplicity
                if img.ndim == 4 and img.shape[0] > 1:
                    # If a batch is connected, use every image in the batch
                    for i in range(img.shape[0]):
                        images.append(img[i])
                else:
                    images.append(img)

        # Build multimodal content
        content: List[dict[str, Any]] = []

        # Add images first (or after text — both orders are accepted by the API)
        for tensor in images:
            pil = _tensor_to_pil(tensor)
            data_url = _pil_to_base64_data_url(pil, format="JPEG", quality=92)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": data_url,
                        "detail": image_detail if image_detail != "auto" else "high",
                    },
                }
            )

        # Text instruction
        user_text = brief.strip()
        if images:
            user_text = (
                f"Creative brief:\n{user_text}\n\n"
                "Use the attached reference image(s) for style, composition, subject details, "
                "color palette, and mood. Produce one enhanced prompt only."
            )
        else:
            user_text = f"Creative brief:\n{user_text}\n\nProduce one enhanced prompt only."

        content.append({"type": "text", "text": user_text})

        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": content},
        ]

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            raise RuntimeError(f"xAI API request failed: {e}") from e

        if not response.choices:
            raise RuntimeError("xAI API returned no choices.")

        enhanced = (response.choices[0].message.content or "").strip()
        if not enhanced:
            raise RuntimeError("xAI API returned an empty response.")

        return (enhanced,)


# ---------------------------------------------------------------------------
# Optional simpler text-only node (no images)
# ---------------------------------------------------------------------------

class GrokPromptEnhancerTextOnly:
    """Lightweight text-only version of the enhancer (no vision)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brief": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a cyberpunk street market at night",
                    },
                ),
                "model": (
                    [
                        "grok-4.5",
                        "grok-4.3",
                        "grok-4",
                        "grok-4.20-non-reasoning",
                        "grok-4.20-reasoning",
                    ],
                    {"default": "grok-4.5"},
                ),
            },
            "optional": {
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_SYSTEM_PROMPT,
                    },
                ),
                "api_key": ("STRING", {"default": ""}),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "max_tokens": (
                    "INT",
                    {"default": 1024, "min": 64, "max": 4096, "step": 64},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = "xAI/Grok"

    def enhance(
        self,
        brief: str,
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        api_key: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Tuple[str]:
        # Re-use the main node logic with no images
        main = GrokPromptEnhancer()
        return main.enhance(
            brief=brief,
            model=model,
            system_prompt=system_prompt,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "GrokPromptEnhancer": GrokPromptEnhancer,
    "GrokPromptEnhancerTextOnly": GrokPromptEnhancerTextOnly,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GrokPromptEnhancer": "Grok Prompt Enhancer (Vision)",
    "GrokPromptEnhancerTextOnly": "Grok Prompt Enhancer (Text Only)",
}
