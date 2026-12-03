from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _renormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    rgb = x.float() * std + mean
    return 2.0 * rgb - 1.0


def _position_embeddings(
    grid: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
    heights: torch.Tensor,
    widths: torch.Tensor,
) -> torch.Tensor:
    def weights(indices: torch.Tensor, targets: torch.Tensor, size: int) -> torch.Tensor:
        center = (size / targets.float()) * (indices.float() + 0.5)
        distance = torch.arange(size, device=grid.device, dtype=torch.float32)[None, :] + 0.5
        w = (1.0 - (distance - center[:, None]).abs()).clamp(min=0.0)
        return w / w.sum(dim=1, keepdim=True)

    result = torch.einsum(
        "ni,nj,ijd->nd",
        weights(y, heights, grid.shape[0]),
        weights(x, widths, grid.shape[1]),
        grid.float(),
    )
    return result.to(grid.dtype)


def _rotary(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
    dim = q.shape[-1]
    frequencies = 1.0 / (
        10000.0 ** (torch.arange(0, dim, 4, device=q.device, dtype=torch.float32) / dim)
    )
    angles = torch.cat(
        (
            positions[:, 1, None].float() * frequencies,
            positions[:, 0, None].float() * frequencies,
        ),
        dim=-1,
    )
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    def rotate(value: torch.Tensor) -> torch.Tensor:
        pairs = value.float().reshape(*value.shape[:-1], -1, 2)
        even, odd = pairs[..., 0], pairs[..., 1]
        return (
            torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
            .flatten(-2)
            .to(value.dtype)
        )

    return rotate(q), rotate(k)


class Inkling2VisionAttention(nn.Module):
    def __init__(self, width: int, heads: int, dtype: torch.dtype):
        super().__init__()
        self.num_heads = heads
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width, dtype=dtype)
        self.k_proj = nn.Linear(width, width, dtype=dtype)
        self.v_proj = nn.Linear(width, width, dtype=dtype)
        self.out_proj = nn.Linear(width, width, dtype=dtype)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor, lengths: list[int], cu_seqlens: torch.Tensor):
        shape = (-1, self.num_heads, self.head_dim)
        q = self.q_proj(hidden).reshape(shape)
        k = self.k_proj(hidden).reshape(shape)
        v = self.v_proj(hidden).reshape(shape)
        q, k = _rotary(q, k, positions)
        output = torch.cat(
            [
                F.scaled_dot_product_attention(
                    qi.transpose(0, 1).unsqueeze(0),
                    ki.transpose(0, 1).unsqueeze(0),
                    vi.transpose(0, 1).unsqueeze(0),
                    scale=self.head_dim**-0.5,
                )
                .squeeze(0)
                .transpose(0, 1)
                for qi, ki, vi in zip(
                    q.split(lengths), k.split(lengths), v.split(lengths)
                )
            ]
        )
        return self.out_proj(output.reshape(hidden.shape))


class Inkling2VisionMLP(nn.Module):
    def __init__(self, width: int, intermediate_size: int, dtype: torch.dtype):
        super().__init__()
        self.c_fc = nn.Linear(width, intermediate_size, dtype=dtype)
        self.c_proj = nn.Linear(intermediate_size, width, dtype=dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(hidden).float()).to(hidden.dtype))


class Inkling2VisionLayerScale(nn.Module):
    def __init__(self, width: int, dtype: torch.dtype):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width, dtype=dtype))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.gamma


class Inkling2VisionLayer(nn.Module):
    def __init__(self, config: dict, dtype: torch.dtype):
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.ln_1 = nn.LayerNorm(width, eps=eps, dtype=dtype)
        self.self_attn = Inkling2VisionAttention(width, config["num_attention_heads"], dtype)
        self.ln_2 = nn.LayerNorm(width, eps=eps, dtype=dtype)
        self.mlp = Inkling2VisionMLP(width, int(width * config["mlp_ratio"]), dtype)
        self.ls_1 = Inkling2VisionLayerScale(width, dtype)
        self.ls_2 = Inkling2VisionLayerScale(width, dtype)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor, lengths: list[int], cu_seqlens: torch.Tensor):
        ln1 = F.layer_norm(hidden.float(), (hidden.shape[-1],), self.ln_1.weight.float(), self.ln_1.bias.float(), self.ln_1.eps).to(hidden.dtype)
        hidden = hidden + self.ls_1(self.self_attn(ln1, positions, lengths, cu_seqlens))
        ln2 = F.layer_norm(hidden.float(), (hidden.shape[-1],), self.ln_2.weight.float(), self.ln_2.bias.float(), self.ln_2.eps).to(hidden.dtype)
        return hidden + self.ls_2(self.mlp(ln2))


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: dict, dtype: torch.dtype):
        super().__init__()
        width = config["hidden_size"]
        self.patch_embedding = nn.Linear(
            3 * config["native_patch_size"] ** 2,
            width,
            bias=False,
            dtype=dtype,
        )
        self.position_embedding = nn.Parameter(
            torch.empty(config["posemb_grid_size"] ** 2, width, dtype=dtype)
        )
        self.class_embedding = nn.Parameter(torch.empty(width, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.empty(width, dtype=dtype))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.patch_embedding(pixels)


class Inkling2VisionBackbone(nn.Module):
    def __init__(self, config: dict, dtype: torch.dtype):
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config, dtype)
        self.ln_pre = nn.LayerNorm(
            config["hidden_size"],
            eps=config["layer_norm_eps"],
            dtype=dtype,
        )
        self.layers = nn.ModuleList(
            [Inkling2VisionLayer(config, dtype) for _ in range(config["num_hidden_layers"])]
        )


class Inkling2VisionEncoder(nn.Module):
    def __init__(self, vision_config: dict, text_hidden_size: int):
        super().__init__()
        dtype = torch.get_default_dtype()
        if dtype not in (torch.float16, torch.bfloat16):
            dtype = torch.float16
        self.config = vision_config
        self.text_hidden_size = text_hidden_size
        self.patch_size = int(vision_config["native_patch_size"])
        self.merge_size = int(vision_config["adapter_merge_size"])
        self.temporal_patch_size = int(vision_config["temporal_patch_size"])
        self.backbone = Inkling2VisionBackbone(vision_config, dtype)
        hidden_size = int(vision_config["projection_hidden_dim"])
        self.proj_in = nn.Linear(
            self.merge_size**2 * int(vision_config["hidden_size"]),
            hidden_size,
            bias=bool(vision_config["projector_bias"]),
            dtype=dtype,
        )
        self.proj_out = nn.Linear(
            hidden_size,
            text_hidden_size,
            bias=bool(vision_config["projector_bias"]),
            dtype=dtype,
        )
        for name, values in (
            ("_clip_mean", (0.48145466, 0.4578275, 0.40821073)),
            ("_clip_std", (0.26862954, 0.26130258, 0.27577711)),
        ):
            self.register_buffer(
                name,
                torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, 1, 3),
                persistent=False,
            )

    def _preprocess_patches(self, patches: torch.Tensor) -> torch.Tensor:
        x = _renormalize(patches, self._clip_mean, self._clip_std)
        x = x.mean(dim=1)
        return x.permute(0, 3, 1, 2).contiguous().to(self.proj_out.weight.dtype)

    def _embed_images(self, patches: torch.Tensor, grid: list[list[int]]):
        m, p = self.merge_size, self.patch_size
        pixels, positions, heights, widths = [], [], [], []
        for image, (_, height, width) in zip(
            patches.split([h * w for _, h, w in grid]), grid
        ):
            native = image.reshape(height, width, 3, m, p, m, p)
            native = native.permute(0, 3, 1, 5, 4, 6, 2).reshape(-1, p * p * 3)
            pixels.extend((native.new_zeros((1, native.shape[1])), native))
            rows = torch.arange(height * width * m * m, device=patches.device)
            coordinates = torch.stack((rows // (width * m), rows % (width * m)), -1)
            positions.extend((coordinates.new_zeros((1, 2)), coordinates))
            heights.append(rows.new_full((rows.numel() + 1,), height * m))
            widths.append(rows.new_full((rows.numel() + 1,), width * m))
        pixels_cat = torch.cat(pixels)
        pos_cat = torch.cat(positions)
        lengths = [h * w * m * m + 1 for _, h, w in grid]
        cu_seqlens = torch.tensor(
            [0, *lengths], dtype=torch.int32, device=patches.device
        ).cumsum(0, dtype=torch.int32)
        embeddings = self.backbone.embeddings
        hidden = embeddings(pixels_cat)
        grid_size = int(self.config["posemb_grid_size"])
        hidden = hidden + _position_embeddings(
            embeddings.position_embedding.reshape(grid_size, grid_size, -1),
            pos_cat[:, 0].contiguous(),
            pos_cat[:, 1].contiguous(),
            torch.cat(heights),
            torch.cat(widths),
        )
        cls_rows = cu_seqlens[:-1].long()
        hidden[cls_rows] = embeddings.class_embedding + embeddings.cls_position_embedding
        pos_cat = (pos_cat + 1).to(torch.int32)
        pos_cat[cls_rows] = 0
        ln_pre = self.backbone.ln_pre
        hidden = F.layer_norm(
            hidden.float(),
            (hidden.shape[-1],),
            ln_pre.weight.float(),
            ln_pre.bias.float(),
            ln_pre.eps,
        ).to(hidden.dtype)
        return hidden, pos_cat, lengths, cu_seqlens

    def _pool(self, hidden: torch.Tensor, grid: list[list[int]], lengths: list[int]) -> torch.Tensor:
        m, width = self.merge_size, hidden.shape[-1]
        return torch.cat(
            [
                image[1:]
                .reshape(h, m, w, m, width)
                .permute(0, 2, 1, 3, 4)
                .reshape(h * w, m * m * width)
                for image, (_, h, w) in zip(hidden.split(lengths), grid)
            ]
        )

    def forward(self, vision_patches_bthwc: torch.Tensor, vision_grid_thw: torch.Tensor) -> torch.Tensor:
        grid = vision_grid_thw.cpu().tolist()
        if not grid:
            return self.proj_out.weight.new_empty((0, self.text_hidden_size))
        patches = self._preprocess_patches(vision_patches_bthwc)
        hidden, positions, lengths, cu_seqlens = self._embed_images(patches, grid)
        for layer in self.backbone.layers:
            hidden = layer(hidden, positions, lengths, cu_seqlens)
        hidden = self._pool(hidden, grid, lengths)
        return self.proj_out(F.gelu(self.proj_in(hidden).float()).to(hidden.dtype))
