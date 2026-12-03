from __future__ import annotations

import base64
import io
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from transformers.image_processing_utils import BatchFeature

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.2613026, 0.2757771], dtype=np.float32)

IMAGE_TOKEN_ID_CHAT = 200054  # <|unused_200054|> in chat_template.jinja
IMAGE_TOKEN_ID_TML = 200005


def _load_image_bytes(image) -> bytes:
    if isinstance(image, Mapping):
        image = image["url"]
    elif hasattr(image, "url") and not isinstance(image, (bytes, bytearray, memoryview, str, os.PathLike, Image.Image)):
        image = image.url
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        mode = "RGBA" if has_alpha else "RGB"
        with image.convert(mode) as px:
            px.save(buf, format="PNG")
        return buf.getvalue()
    if isinstance(image, os.PathLike):
        return Path(image).read_bytes()
    if not isinstance(image, str):
        raise TypeError(f"Unsupported image input type: {type(image)}")
    if image.startswith("data:"):
        header, sep, payload = image.partition(",")
        if not sep or ";base64" not in header:
            raise ValueError("Expected base64 data URI")
        return base64.b64decode(payload, validate=True)
    if image.startswith(("http://", "https://")):
        with urlopen(image, timeout=30) as resp:
            return resp.read()
    return Path(image.removeprefix("file://")).read_bytes()


def _decode_rgb(image_bytes: bytes) -> np.ndarray:
    if image_bytes.startswith(b"\xff\xd8") and not image_bytes.endswith(b"\xff\xd9"):
        image_bytes += b"\xff\xd9"
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.load()
        has_alpha = "A" in img.getbands() or "transparency" in img.info
        if not has_alpha:
            return np.array(img.convert("RGB"), dtype=np.uint8)
        rgba = np.array(img.convert("RGBA"), dtype=np.uint16)
    h, w, _ = rgba.shape
    y, x = np.ogrid[:h, :w]
    bg = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    return ((rgba[:, :, :3] * alpha + bg[:, :, None] * (255 - alpha) + 127) // 255).astype(np.uint8)


class Inkling2ImageProcessor:
    patch_size = 40
    temporal_patch_size = 2

    @classmethod
    def from_pretrained(cls, path, **kwargs) -> "Inkling2ImageProcessor":
        return cls()

    def _encode_one(self, image):
        pixels = _decode_rgb(_load_image_bytes(image))
        height, width, _ = pixels.shape
        rows, cols = (height + 39) // 40, (width + 39) // 40
        padded = np.full((rows * 40, cols * 40, 3), -1, dtype=np.float32)
        padded[:height, :width] = pixels
        normalized = (padded / np.float32(255) - _MEAN) / _STD
        patches = (
            torch.from_numpy(normalized)
            .reshape(rows, 40, cols, 40, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(rows * cols, 1, 40, 40, 3)
            .to(torch.float16)
            .expand(-1, 2, -1, -1, -1)
            .contiguous()
        )
        grid = torch.tensor([[1, rows, cols]], dtype=torch.int64)
        orig = torch.tensor([[1, height, width]], dtype=torch.int64)
        return rows * cols, patches, grid, orig

    def preprocess(self, images, return_tensors: str = "pt") -> BatchFeature:
        if not isinstance(images, (list, tuple)):
            images = [images]
        encoded = [self._encode_one(im) for im in images]
        num_tokens = [e[0] for e in encoded]
        data = {
            "vision_patches_bthwc": (
                torch.cat([e[1] for e in encoded], dim=0)
                if encoded
                else torch.empty((0, 2, 40, 40, 3), dtype=torch.float16)
            ),
            "vision_grid_thw": (
                torch.cat([e[2] for e in encoded], dim=0)
                if encoded
                else torch.empty((0, 3), dtype=torch.int64)
            ),
            "vision_original_thw": (
                torch.cat([e[3] for e in encoded], dim=0)
                if encoded
                else torch.empty((0, 3), dtype=torch.int64)
            ),
            "num_tokens": num_tokens,
        }
        return BatchFeature(data=data, tensor_type=None)

    __call__ = preprocess


class Inkling2HFProcessor:
    def __init__(self, tokenizer, image_processor: Inkling2ImageProcessor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.chat_template = getattr(tokenizer, "chat_template", None)

    @classmethod
    def from_pretrained(cls, path, *args, tokenizer_path=None, revision=None, **kwargs):
        from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

        tok_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("trust_remote_code", "use_fast")
        }
        tok = get_tokenizer(tokenizer_path or path, *args, tokenizer_revision=revision, **tok_kwargs)
        return cls(tok, Inkling2ImageProcessor.from_pretrained(path, revision=revision))
