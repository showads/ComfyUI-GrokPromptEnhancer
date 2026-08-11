# ComfyUI-GrokPromptEnhancer

Custom nodes that use the **xAI Grok API** to turn a short creative brief (plus optional reference images) into a high-quality, detailed generation prompt.

Perfect for Flux, SDXL, SD3, Grok Imagine, Kling, Luma, and other modern image/video models.

## Nodes

| Node | Description |
|------|-------------|
| **Grok Prompt Enhancer (Vision)** | Accepts a text brief + up to 4 reference images. Uses Grok vision to incorporate style, composition, colors, and subject details from the images. |
| **Grok Prompt Enhancer (Text Only)** | Lightweight text-only version (no images). |

Both nodes output a single `STRING` containing the enhanced prompt.

## Installation

### 1. Clone into custom_nodes

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/YOUR_USERNAME/ComfyUI-GrokPromptEnhancer.git
```

### 2. Install dependencies

```bash
# From the ComfyUI root or the custom node folder
pip install -r ComfyUI-GrokPromptEnhancer/requirements.txt
```

Or just:

```bash
pip install openai Pillow
```

### 3. Provide your xAI API key

You have two options:

**A. Environment variable (recommended on servers / RunPod)**

```bash
export XAI_API_KEY="xai-your-key-here"
```

**B. Node input**  
Paste the key into the `api_key` field on the node (it is stored only for that session / workflow).

Get a key at: https://console.x.ai

### 4. Restart ComfyUI

The nodes appear under **xAI → Grok**.

## Usage example

1. Add **Grok Prompt Enhancer (Vision)**.
2. Type a short brief, e.g.  
   `a lone samurai standing in the rain under neon lights`
3. (Optional) Connect 1–4 reference images.
4. Choose a model (default `grok-4.5` works well).
5. Run → the `enhanced_prompt` output is a rich, ready-to-use prompt.
6. Feed that string into your favorite text-to-image / text-to-video node.

### Tips

- Vision models (`grok-4.5`, `grok-4.3`, older vision models) understand the reference images.
- Use `image_detail = high` for best results when style matching is important.
- You can override the system prompt if you want a different style of rewriting (more tags, more cinematic language, shorter prompts, etc.).
- Temperature 0.6–0.8 is a good starting range.

## Requirements

- ComfyUI
- Python 3.10+
- `openai` Python package (xAI is OpenAI-compatible)
- An xAI API key from https://console.x.ai

**Note:** SuperGrok / X Premium subscriptions do **not** include API credits. The developer API is billed separately (pay-per-token).

## Limitations

- Currently supports **images** as visual references. Video and audio understanding for prompt enhancement is not yet exposed through the same chat-completions path used here.
- Images are sent as base64 JPEG; very large batches can increase token cost.
- Max practical number of reference images is usually 3–4 for best quality/cost ratio.

## License

MIT

## Credits

Built for the ComfyUI community. Uses the official xAI API (`https://api.x.ai/v1`).
