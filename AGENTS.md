# AGENTS.md

Instructions for AI coding agents working on this repository.

## Project overview

This is a **ComfyUI custom node package** that calls the xAI Grok API to enhance generation prompts.

Main entry points:
- `nodes.py` — contains the node classes and registration (`NODE_CLASS_MAPPINGS`)
- `__init__.py` — re-exports the mappings so ComfyUI can load the package

## Key conventions

- Follow standard ComfyUI custom node patterns:
  - Class method `INPUT_TYPES`
  - `RETURN_TYPES` / `RETURN_NAMES`
  - `FUNCTION` pointing to the method that does the work
  - `CATEGORY = "xAI/Grok"`
- Images arrive as ComfyUI `IMAGE` tensors (`torch.Tensor`, shape BHWC or HWC, float in [0, 1]).
- Convert tensors → PIL → base64 data URLs before sending to the vision API.
- Prefer the official OpenAI-compatible client (`openai` package with `base_url="https://api.x.ai/v1"`).
- Never hard-code API keys. Always read from the node input or `XAI_API_KEY` env var.
- Keep the default system prompt focused on producing clean, ready-to-use generation prompts with no extra commentary.

## Adding new features

When adding support for video/audio or new models:
1. Check current xAI docs (docs.x.ai) for supported modalities on the chat completions / responses endpoints.
2. Prefer base64 or temporary public URLs for media.
3. Update both the Vision and Text-Only nodes if the change is relevant.
4. Update `README.md` and this file.

## Testing

- Manual testing inside a running ComfyUI instance is the primary method.
- Use a cheap/fast model for quick iteration (`grok-4.20-non-reasoning` or similar).
- Verify both with and without images attached.
- Confirm the node fails gracefully with a clear error when no API key is present.

## Packaging / release

- Keep dependencies minimal (`openai`, `Pillow`, `numpy`).
- Do not include secrets or example API keys in the repo.
- The package should be installable simply by cloning into `ComfyUI/custom_nodes/`.
