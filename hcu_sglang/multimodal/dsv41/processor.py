from __future__ import annotations

import torch

try:
    from sglang.srt.managers.req_types import Modality, MultimodalDataItem, MultimodalProcessorOutput
except ImportError:
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalProcessorOutput

from hcu_sglang.multimodal.dsv41.encoder import num_image_tokens


def _check_placeholder_count(self, ids, num_images):
    num_placeholders = ids.count(self.image_token_id)
    if num_placeholders != num_images:
        raise ValueError(
            "Image placeholders and images must match: "
            f"{num_placeholders} placeholders != {num_images} images"
        )


def _expand_image_spans(self, ids, counts):
    """Expand the i-th image placeholder in ``ids`` into ``counts[i]`` copies.

    Returns ``(tokens, offsets)`` with one inclusive ``(start, end)`` per image.
    """
    self._check_placeholder_count(ids, len(counts))
    remaining = iter(counts)
    tokens, offsets = [], []
    for token in ids:
        if token != self.image_token_id:
            tokens.append(token)
            continue
        count = next(remaining)
        start = len(tokens)
        tokens.extend([self.image_token_id] * count)
        offsets.append((start, start + count - 1))
    return tokens, offsets


def get_mm_data(self, prompt, embeddings, **kwargs):
    """Rebuild EPD inputs on the language node from encoder-returned spans.

    The prompt carries one image placeholder per image; each grid
    ``(n_llm_h, n_llm_w)`` sets its span length, matching the IFB layout.
    Row-count checks against the received embeddings live in
    ``get_validated_mm_data``.
    """
    img_grid_thw = kwargs.get("img_grid_thw", None)
    if img_grid_thw is None:
        raise ValueError(
            "DeepSeek-V4.1 EPD assembly requires img_grid_thw metadata"
        )
    grid_tensor = torch.as_tensor(img_grid_thw, device="cpu")
    if grid_tensor.ndim != 2 or grid_tensor.shape[1] != 2:
        raise ValueError("V4.1 EPD requires an [images, 2] aligner grid")
    grids = grid_tensor.tolist()
    ids = (
        self._processor.encode(prompt) if isinstance(prompt, str) else list(prompt)
    )

    embedding = embeddings[Modality.IMAGE]
    if not isinstance(embedding, torch.Tensor):
        embedding = torch.as_tensor(embedding)
    if embedding.ndim < 2:
        raise ValueError(
            "DeepSeek-V4.1 EPD image embeddings must have at least 2 dimensions"
        )
    if embedding.ndim != 2:
        embedding = embedding.reshape(-1, embedding.shape[-1])
    expected_width = self.hf_config.hidden_size
    if embedding.shape[1] != expected_width:
        raise ValueError(
            "DeepSeek-V4.1 EPD embedding width mismatch: "
            f"got {embedding.shape[1]}, expected {expected_width}"
        )

    expected_rows = sum(num_image_tokens(h, w) for h, w in grids)
    if embedding.shape[0] != expected_rows:
        raise ValueError(f"V4.1 EPD rows mismatch: {embedding.shape[0]} != {expected_rows}")
    tokens, offsets = self._expand_image_spans(
        ids, [num_image_tokens(lh, lw) for lh, lw in grids]
    )
    items, consumed = [], 0
    for start, end in offsets:
        count = end - start + 1
        items.append(
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(start, end)],
                precomputed_embeddings=embedding[consumed : consumed + count],
            )
        )
        consumed += count
    return MultimodalProcessorOutput(
        input_ids=tokens,
        mm_items=items,
        im_token_id=self.image_token_id,
    )
