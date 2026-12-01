"""Residual-stream activation extraction, attention-sink handling, and disk cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from src.datasets import TextExample


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the transformer decoder layer stack across standard HF causal & VLM-wrapped LMs."""
    # Check standard causal LM paths and multimodal-wrapped language backbones (Qwen3.5, Gemma 3/4)
    candidate_paths = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    )
    for path in candidate_paths:
        obj: Any = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.ModuleList):
            return obj
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__}: could not locate decoder layers."
    )


def _tokenizer_adds_bos(tokenizer: Any) -> bool:
    """Detect empirically whether tokenizer(..., add_special_tokens=True) prepends a BOS token."""
    if bool(getattr(tokenizer, "add_bos_token", False)):
        return True
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    try:
        with_spec = tokenizer("hello", add_special_tokens=True)["input_ids"]
        no_spec = tokenizer("hello", add_special_tokens=False)["input_ids"]
        return len(with_spec) > len(no_spec) and with_spec[0] == bos_id
    except Exception:
        return False


def format_prompts(
    texts: Sequence[str],
    tokenizer: Any,
    use_chat_template: bool = False,
    prepend_sink_if_no_bos: bool = True,
    sink_prefix: str = "\n",
) -> list[str]:
    """Format prompts consistently while guarding against position-0 attention sinks.

    Plato's Imprint (Vernij, 2026) showed that models without an automatic BOS token
    (e.g., Qwen2.5, OLMo-2) dump massive attention-sink spikes onto position 0, collapsing
    entity geometry to effective rank ~1.01. Prepending a plain newline moves the sink off
    content tokens without triggering special-token anomalies.
    """
    formatted: list[str] = []
    has_auto_bos = _tokenizer_adds_bos(tokenizer)

    for text in texts:
        if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": text}]
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            prompt = text
            if prepend_sink_if_no_bos and not has_auto_bos and not prompt.startswith(sink_prefix):
                prompt = sink_prefix + prompt
        formatted.append(prompt)
    return formatted


@torch.no_grad()
def extract_last_token_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: Sequence[TextExample],
    batch_size: int = 16,
    max_length: int = 512,
    use_chat_template: bool = False,
    prepend_sink_if_no_bos: bool = True,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract residual-stream hidden states at the last non-pad token of every layer.

    Returns:
        np.ndarray of shape [N, num_layers, hidden_size], dtype float16.
    """
    model.eval()
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    device = next(model.parameters()).device

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = format_prompts(
        [ex.text for ex in examples],
        tokenizer=tokenizer,
        use_chat_template=use_chat_template,
        prepend_sink_if_no_bos=prepend_sink_if_no_bos,
    )

    layer_buffers: list[torch.Tensor | None] = [None] * num_layers
    handles = []

    def _make_hook(idx: int):
        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            layer_buffers[idx] = hidden.detach()
        return _hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(_make_hook(idx)))

    chunks: list[np.ndarray] = []
    iterator = range(0, len(prompts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Extracting activations")

    try:
        for start in iterator:
            batch_prompts = prompts[start : start + batch_size]
            # apply_chat_template(tokenize=False) already includes BOS/special tokens;
            # passing add_special_tokens=False avoids the HF double-BOS bug on Llama/Tulu/OLMo.
            tok_kwargs: dict[str, Any] = {
                "return_tensors": "pt",
                "padding": True,
                "truncation": True,
                "max_length": max_length,
            }
            if use_chat_template:
                tok_kwargs["add_special_tokens"] = False
            enc = tokenizer(batch_prompts, **tok_kwargs)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            # Find index of the last non-padding token per row (works for left or right padding)
            bsz, seq_len = attention_mask.shape
            positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
            last_idx = (positions * attention_mask).argmax(dim=1)
            batch_rows = torch.arange(bsz, device=device)

            _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            batch_layers = []
            for idx in range(num_layers):
                h = layer_buffers[idx]
                assert h is not None, f"Hook for layer {idx} did not fire."
                vec = h[batch_rows, last_idx, :].to(dtype=torch.float16, device="cpu").numpy()
                batch_layers.append(vec)
                layer_buffers[idx] = None

            # [B, L, D]
            chunks.append(np.stack(batch_layers, axis=1))
    finally:
        for h in handles:
            h.remove()

    return np.concatenate(chunks, axis=0)


def save_activation_cache(
    cache_dir: str | Path,
    name: str,
    activations: np.ndarray,
    examples: Sequence[TextExample],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save float16 activations and aligned example metadata to disk."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    meta_path = out_dir / f"{name}.json"

    np.savez(npz_path, activations=activations.astype(np.float16))
    payload = {
        "name": name,
        "shape": list(activations.shape),
        "metadata": metadata or {},
        "examples": [
            {
                "example_id": ex.example_id,
                "text": ex.text,
                "label": ex.label,
                "group_id": ex.group_id,
                "domain": ex.domain,
            }
            for ex in examples
        ],
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return npz_path


def load_activation_cache(
    cache_dir: str | Path,
    name: str,
) -> tuple[np.ndarray, list[TextExample], dict[str, Any]]:
    """Load cached activations and TextExample list from disk."""
    base = Path(cache_dir)
    arr = np.load(base / f"{name}.npz")["activations"]
    meta = json.loads((base / f"{name}.json").read_text(encoding="utf-8"))
    examples = [TextExample(**row) for row in meta["examples"]]
    return arr, examples, meta.get("metadata", {})
