from __future__ import annotations

import os

import math
from array import array
from collections.abc import Collection, Iterable
from functools import partial
from typing import Literal, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.jit_kernel.sm70_inkling2_moe import load_moe_ext
from sglang.jit_kernel.sm70_inkling2_ops import (
    _load_ext,
    block_attn_res,
    dense_fp16,
    dequant_u8_to_f16,
    finalize_layer,
    l2_clip,
    message_controllers,
    message_controllers_3d,
    qkvr_norm_clip,
    quantize_w8_u8,
    rel_extend_attention_gate_sink,
    rel_split_kv_attention_gate_sink,
    rms_norm,
    router_topk8_sm70,
)


def _w8a16_enabled() -> bool:
    return os.environ.get("SGLANG_SM70_INKLING2_W8A16", "1") != "0"


def _fp16_blocks_enabled() -> bool:
    return os.environ.get("SGLANG_SM70_INKLING2_FP16_BLOCKS", "1") != "0"
from sglang.srt.configs.inkling2 import (
    Inkling2LoopMMConfig,
    Inkling2MMConfig,
    Inkling2ModelConfig,
)
from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.dp_attention import (
    get_attention_tp_group,
    get_attention_tp_rank,
    get_attention_tp_size,
)
from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.utils import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader

QKVR_SHARD_K = 0
QKVR_SHARD_V = 1
QKVR_SHARD_Q = 2
QKVR_SHARD_R = 3
QKVR_SHARD_GATE = 4
QKVR_SHARD_SINK = 5
QKVR_PROJECTION_NAMES = (
    "wk_dv",
    "wv_dv",
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
)
CONTROLLER_MODULES = ("attn", "k", "v", "mlp")
_SIDE_ROWS = {"attn": slice(0, 3), "mlp": slice(3, 4)}
DECODE_MOE_MAX_TOKENS = 32


def _add_prefix(name: str, prefix: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _inkling2_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if get_tensor_model_parallel_world_size() <= 1:
        return x
    tp_group = get_tp_group()
    if getattr(tp_group, "_sm70_nv2_p2p", False):
        from sglang.jit_kernel import sm70_nv2_p2p as nv2
        nbytes = x.numel() * x.element_size()
        if nbytes <= 768 * 1024 and nv2.can_push_ar(x):
            return nv2.push_ar_f16(x)
        if nbytes <= 16 * 1024 * 1024 and nv2.can_all_reduce_2shot(x):
            return nv2.all_reduce_2shot_f16(x)
        if nbytes > 16 * 1024 * 1024 and tp_group.pynccl_comm is not None:
            with tp_group.pynccl_comm.change_state(enable=True):
                tp_group.pynccl_comm.all_reduce(x)
            return x
    return tensor_model_parallel_all_reduce(x)


def _inkling2_tp_top1_gather(
    local_vals: torch.Tensor,
    global_ids: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    if tp_size == 1:
        return global_ids.long()
    tp_group = get_tp_group()
    bs = int(local_vals.shape[0])
    if tp_size in (2, 4) and getattr(tp_group, "_sm70_nv2_p2p", False):
        from sglang.jit_kernel import sm70_nv2_p2p as nv2
        ext = _load_ext()
        if ext is not None and bs > 0:
            buf = torch.empty((tp_size, bs, 4), dtype=torch.float16, device=local_vals.device)
            if nv2.can_push_ar(buf):
                ext.pack_tp_top1_push_ar(
                    local_vals.contiguous(),
                    global_ids.long().contiguous(),
                    buf,
                    int(tp_group.rank_in_group),
                    int(tp_size),
                )
                nv2.push_ar_f16(buf)
                out_ids = torch.empty((bs,), dtype=torch.int64, device=local_vals.device)
                ext.unpack_tp_top1_push_ar(buf, out_ids, int(tp_size))
                return out_ids
    cands = torch.stack((local_vals.float(), global_ids.float()), dim=-1)
    gathered = tp_group.all_gather(cands, dim=-1).reshape(bs, tp_size, 2)
    best_rank = gathered[..., 0].argmax(dim=-1, keepdim=True)
    return torch.gather(gathered[..., 1], 1, best_rank).squeeze(1).long()


class AttentionSources(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


class Inkling2RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        pre_affine: bool = False,
        output_dtype: Optional[torch.dtype] = None,
        elementwise_affine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.output_dtype = output_dtype
        self.weight = (
            nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
            if elementwise_affine
            else None
        )
        self.pre_weight = (
            nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
            if pre_affine
            else None
        )

    def forward(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        target_dtype = self.output_dtype or (
            torch.float16 if x.dtype == torch.float32 else x.dtype
        )
        return rms_norm(
            x,
            self.weight,
            self.eps,
            pre_weight=self.pre_weight,
            output_dtype=target_dtype,
            out=out,
        )


class QKL2Clip(nn.Module):
    def __init__(
        self,
        dim: int,
        threshold: float,
        eps: float,
        num_heads: int,
        learnable_scale: bool,
        *,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.threshold = threshold
        self.eps = eps
        self.tp_rank = tp_rank
        if learnable_scale:
            self.scale = nn.Parameter(
                torch.empty(num_heads, dim, dtype=torch.float16), requires_grad=False
            )
            set_weight_attrs(self.scale, {"weight_loader": self.weight_loader})
        else:
            self.register_parameter("scale", None)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.shape != param.shape:
            loaded_weight = loaded_weight.narrow(
                0, self.tp_rank * param.shape[0], param.shape[0]
            )
        param.data.copy_(loaded_weight.to(param.dtype))

    def forward(self, x: torch.Tensor, *, output_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        return l2_clip(
            x, self.threshold, self.eps, scale=self.scale, output_scale=output_scale
        )


class RelLogitsProj(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.d_rel = d_rel
        self.rel_extent = rel_extent
        self.proj = nn.Parameter(
            torch.empty(d_rel, rel_extent, dtype=torch.float16), requires_grad=False
        )
        self._proj_t: Optional[torch.Tensor] = None

    def get_proj_t(self) -> torch.Tensor:
        if self._proj_t is None or self._proj_t.device != self.proj.device:
            self._proj_t = self.proj.data.t().contiguous()
        return self._proj_t

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        # r: [tokens, heads, d_rel] -> [tokens, heads, rel_extent]
        if r.shape[0] == 0:
            return r.new_empty((0, r.shape[1], self.rel_extent))
        t, h, d = r.shape
        return torch.mm(r.reshape(t * h, d), self.proj).view(t, h, self.rel_extent)


class Inkling2ShortConvPool:
    """Centralized CUDA-graph-safe 4-tap ShortConvolution state pool across all 48 visits."""

    def __init__(
        self,
        num_visits: int,
        hidden_size: int,
        kv_dim: int,
        max_slots: int,
        verify_width: int,
        device: torch.device,
    ):
        self.num_visits = num_visits
        self.hidden_size = hidden_size
        self.kv_dim = kv_dim
        self.max_slots = max_slots
        self.verify_width = max(1, verify_width)
        self.device = device

        # Allocate persistent state outside InferenceMode so in-place updates work in both inference_mode and mm_utils!
        with torch.inference_mode(False):
            self._alloc_buffers(num_visits, max_slots, verify_width, hidden_size, kv_dim, device)

    def _alloc_buffers(self, num_visits, max_slots, verify_width, hidden_size, kv_dim, device):
        # 2 hidden streams per visit (0: attn_sconv, 1: mlp_sconv)
        self.h_cache = torch.zeros(
            (2 * num_visits, max_slots, 3, hidden_size),
            dtype=torch.float16,
            device=device,
        )
        # 2 kv streams per visit (0: k_sconv, 1: v_sconv)
        self.kv_cache = torch.zeros(
            (2 * num_visits, max_slots, 3, kv_dim),
            dtype=torch.float16,
            device=device,
        )
        if verify_width > 1:
            self.h_verify = torch.zeros(
                (2 * num_visits, max_slots, verify_width, 3, hidden_size),
                dtype=torch.float16,
                device=device,
            )
            self.kv_verify = torch.zeros(
                (2 * num_visits, max_slots, verify_width, 3, kv_dim),
                dtype=torch.float16,
                device=device,
            )
        else:
            self.h_verify = None
            self.kv_verify = None

        # Track last kv_loc per active req_pool_idx + 32-entry Radix prefix checkpoint ring
        self.slot_last_kv_loc = torch.full((max_slots,), -1, dtype=torch.int64, device="cpu")
        self.num_ckpts = 32
        self.ckpt_kv_locs = [-1] * self.num_ckpts
        self.ckpt_cursor = 0
        self.ckpt_h = torch.zeros(
            (self.num_ckpts, 2 * num_visits, 3, hidden_size),
            dtype=torch.float16,
            device=device,
        )
        self.ckpt_kv = torch.zeros(
            (self.num_ckpts, 2 * num_visits, 3, kv_dim),
            dtype=torch.float16,
            device=device,
        )

        # Current step metadata
        self.mode: int = 0
        self.req_slots: Optional[torch.Tensor] = None
        self.qo_indptr: Optional[torch.Tensor] = None
        self.seq_idx_map: Optional[torch.Tensor] = None
        self.cur_verify_width: int = 1

    def prepare_step(self, forward_batch: ForwardBatch, total_tokens: int) -> None:
        fmode = forward_batch.forward_mode
        req_slots = forward_batch.req_pool_indices.to(torch.int64)
        self.req_slots = req_slots
        bs = int(forward_batch.batch_size)

        if fmode.is_decode_or_idle():
            self.mode = 0
            self.qo_indptr = None
            self.seq_idx_map = None
            self.cur_verify_width = 1
        elif fmode.is_target_verify():
            self.mode = 2
            self.qo_indptr = None
            self.seq_idx_map = None
            self.cur_verify_width = max(1, total_tokens // max(1, bs))
        else:
            # EXTEND / prefill (never CUDA-graphed)
            self.mode = 1
            self.cur_verify_width = 1
            ext_lens = forward_batch.extend_seq_lens
            if ext_lens is None:
                ext_lens_cpu = list(forward_batch.extend_seq_lens_cpu or [total_tokens])
                ext_lens = torch.tensor(ext_lens_cpu, dtype=torch.int32, device=self.device)
            else:
                ext_lens = ext_lens.to(torch.int32)
            self.qo_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
            if bs > 0:
                torch.cumsum(ext_lens, dim=0, out=self.qo_indptr[1:])
                self.seq_idx_map = torch.repeat_interleave(
                    torch.arange(bs, dtype=torch.int32, device=self.device),
                    ext_lens.long(),
                )
            else:
                self.seq_idx_map = torch.empty(0, dtype=torch.int32, device=self.device)

            # Initialize / restore prefix conv state per request
            prefix_lens_cpu = forward_batch.extend_prefix_lens_cpu
            slots_cpu = req_slots[:bs].cpu().tolist()
            req_to_token = get_attn_backend().req_to_token
            for b, slot in enumerate(slots_cpu):
                if slot <= 0:
                    continue
                plen = int(prefix_lens_cpu[b]) if prefix_lens_cpu is not None else 0
                if plen == 0:
                    self.h_cache[:, slot].zero_()
                    self.kv_cache[:, slot].zero_()
                    self.slot_last_kv_loc[slot] = -1
                else:
                    last_loc = int(req_to_token[slot, plen - 1].item())
                    if int(self.slot_last_kv_loc[slot].item()) != last_loc:
                        if last_loc in self.ckpt_kv_locs:
                            ci = self.ckpt_kv_locs.index(last_loc)
                            self.h_cache[:, slot].copy_(self.ckpt_h[ci])
                            self.kv_cache[:, slot].copy_(self.ckpt_kv[ci])
                        else:
                            self.h_cache[:, slot].zero_()
                            self.kv_cache[:, slot].zero_()

    def finish_step(self, forward_batch: ForwardBatch) -> None:
        if self.mode != 1:
            return
        bs = int(forward_batch.batch_size)
        if bs <= 0:
            return
        slots_cpu = self.req_slots[:bs].cpu().tolist()
        seq_lens_cpu = (
            forward_batch.seq_lens_cpu.tolist()
            if forward_batch.seq_lens_cpu is not None
            else forward_batch.seq_lens[:bs].cpu().tolist()
        )
        req_to_token = get_attn_backend().req_to_token
        for b, slot in enumerate(slots_cpu):
            if slot <= 0:
                continue
            slen = int(seq_lens_cpu[b])
            if slen > 0:
                end_loc = int(req_to_token[slot, slen - 1].item())
                self.slot_last_kv_loc[slot] = end_loc
                ci = self.ckpt_cursor
                self.ckpt_cursor = (self.ckpt_cursor + 1) % self.num_ckpts
                self.ckpt_kv_locs[ci] = end_loc
                self.ckpt_h[ci].copy_(self.h_cache[:, slot])
                self.ckpt_kv[ci].copy_(self.kv_cache[:, slot])

    def commit_verify(self, req_pool_indices: torch.Tensor, commit_lens: torch.Tensor) -> None:
        if self.h_verify is None or self.kv_verify is None:
            return
        ext = _load_ext()
        bs = int(commit_lens.shape[0])
        if bs <= 0:
            return
        slots = req_pool_indices[:bs].to(torch.int64).contiguous()
        clens = commit_lens[:bs].to(torch.int32).contiguous()
        ext.sconv_commit_verify(self.h_cache, self.h_verify, slots, clens)
        ext.sconv_commit_verify(self.kv_cache, self.kv_verify, slots, clens)


class Inkling2ShortConvolution(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        *,
        is_kv: bool,
        stream_offset: int,  # 0 or 1
        tp_rank: int = 0,
        tp_size: int = 1,
        is_dynamic: bool = False,
        dynamic_input_size: Optional[int] = None,
        n_heads: int = 1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.is_kv = is_kv
        self.stream_offset = stream_offset
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.is_dynamic = is_dynamic
        self.n_heads = n_heads
        self.head_dim = hidden_size // max(1, n_heads)
        self._weight_2d_cache: Optional[torch.Tensor] = None

        if is_dynamic:
            assert dynamic_input_size is not None
            self.register_parameter("weight", None)
            self.weight_proj = nn.Parameter(
                torch.empty(n_heads * kernel_size, dynamic_input_size, dtype=torch.float16),
                requires_grad=False,
            )
            self.static_w = nn.Parameter(
                torch.empty(kernel_size, hidden_size, dtype=torch.float16),
                requires_grad=False,
            )
            set_weight_attrs(self.weight_proj, {"weight_loader": self.weight_proj_loader})
            set_weight_attrs(self.static_w, {"weight_loader": self.static_w_loader})
        else:
            self.weight = nn.Parameter(
                torch.empty(hidden_size, 1, kernel_size, dtype=torch.float16),
                requires_grad=False,
            )
            set_weight_attrs(self.weight, {"weight_loader": self.weight_loader})

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.shape[0] != param.shape[0]:
            loaded_weight = loaded_weight.narrow(
                0, self.tp_rank * param.shape[0], param.shape[0]
            )
        param.data.copy_(loaded_weight.to(param.dtype))
        self._weight_2d_cache = None

    def weight_proj_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.shape != param.shape:
            loaded_weight = loaded_weight.narrow(
                0, self.tp_rank * param.shape[0], param.shape[0]
            )
        param.data.copy_(loaded_weight.to(param.dtype))

    def static_w_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.shape != param.shape:
            loaded_weight = loaded_weight.narrow(
                1, self.tp_rank * param.shape[1], param.shape[1]
            )
        param.data.copy_(loaded_weight.to(param.dtype))

    def prepare_weights(self) -> None:
        if not self.is_dynamic and self.weight is not None:
            w2d = self.weight.data.squeeze(1).contiguous()
            if self._weight_2d_cache is None or self._weight_2d_cache.shape != w2d.shape:
                self._weight_2d_cache = w2d
            else:
                self._weight_2d_cache.copy_(w2d)

    def forward(
        self,
        x: torch.Tensor,
        sconv_pool: Inkling2ShortConvPool,
        visit_id: int,
        *,
        dynamic_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        if x.stride(-1) != 1:
            x = x.contiguous()
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        stream_idx = 2 * visit_id + self.stream_offset
        if self.is_kv:
            cache = sconv_pool.kv_cache[stream_idx]
            vwin = sconv_pool.kv_verify[stream_idx] if sconv_pool.mode == 2 else None
        else:
            cache = sconv_pool.h_cache[stream_idx]
            vwin = sconv_pool.h_verify[stream_idx] if sconv_pool.mode == 2 else None

        if self.is_dynamic:
            assert dynamic_input is not None
            di = dynamic_input if dynamic_input.dtype == x.dtype else dynamic_input.to(x.dtype)
            if 0 < x.shape[0] <= 16 and di.dtype == torch.float16:
                dyn = dense_fp16(di, self.weight_proj).view(x.shape[0], self.n_heads, self.kernel_size)
            else:
                dyn = F.linear(di, self.weight_proj).view(x.shape[0], self.n_heads, self.kernel_size).contiguous()
            w = self.static_w
        else:
            if self._weight_2d_cache is None:
                self.prepare_weights()
            w = self._weight_2d_cache
            dyn = None

        ext = _load_ext()
        ext.sconv_forward(
            x,
            w,
            dyn,
            cache,
            vwin,
            sconv_pool.req_slots,
            sconv_pool.qo_indptr,
            sconv_pool.seq_idx_map,
            y,
            sconv_pool.mode,
            self.head_dim,
            sconv_pool.cur_verify_width,
        )
        return y

    def forward_finalize(
        self,
        x: torch.Tensor,
        sconv_pool: Inkling2ShortConvPool,
        visit_id: int,
        attn_out: torch.Tensor,
        state: "Inkling2AttnResState",
        layer_id: int,
    ) -> None:
        if x.shape[0] == 0:
            state.finalize_layer(layer_id, attn_out, x)
            return
        ext = _load_ext()
        if ext is None or self.is_dynamic or x.dtype != torch.float16:
            y = self.forward(x, sconv_pool, visit_id)
            state.finalize_layer(layer_id, attn_out, y)
            return
        x_c = x if x.is_contiguous() else x.contiguous()
        a_c = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
        if self._weight_2d_cache is None or self._weight_2d_cache.device != x_c.device:
            self.prepare_weights()
        w2d = self._weight_2d_cache
        stream_idx = 2 * visit_id + self.stream_offset
        cache = sconv_pool.h_cache[stream_idx]
        vwin = sconv_pool.h_verify[stream_idx] if sconv_pool.mode == 2 else None
        is_bdy = state.attn_res.is_block_boundary(layer_id)
        if is_bdy:
            state.blocks.append(state.partial.half() if _fp16_blocks_enabled() else state.partial)
            new_partial = torch.empty_like(state.partial)
            ext.sconv_finalize(
                x_c, w2d, cache, vwin,
                sconv_pool.req_slots, sconv_pool.qo_indptr, sconv_pool.seq_idx_map,
                a_c, new_partial, sconv_pool.mode, sconv_pool.cur_verify_width, False,
            )
            state.partial = new_partial
        else:
            ext.sconv_finalize(
                x_c, w2d, cache, vwin,
                sconv_pool.req_slots, sconv_pool.qo_indptr, sconv_pool.seq_idx_map,
                a_c, state.partial, sconv_pool.mode, sconv_pool.cur_verify_width, True,
            )


class Inkling2Attention(nn.Module):
    def __init__(self, config: Inkling2ModelConfig, layer_id: int, is_local: bool, prefix: str = ""):
        super().__init__()
        self.tp_rank = get_attention_tp_rank()
        self.tp_size = get_attention_tp_size()
        self.hidden_size = config.hidden_size
        self.num_total_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        self.num_total_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.num_tp_heads = self.num_total_heads // self.tp_size
        self.num_tp_kv_heads = self.num_total_kv_heads // self.tp_size
        self.d_rel = config.d_rel
        self.is_local = is_local
        self.layer_id = layer_id
        self.scaling = self.head_dim**-0.5
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.sliding_window_size = config.sliding_window_size if is_local else -1
        self.log_scaling_n_floor = config.log_scaling_n_floor
        self.log_scaling_alpha = config.log_scaling_alpha

        output_sizes = [
            self.num_total_kv_heads * self.head_dim,  # K
            self.num_total_kv_heads * self.head_dim,  # V
            self.num_total_heads * self.head_dim,     # Q
            self.num_total_heads * self.d_rel,        # R
            self.num_total_heads * self.head_dim,     # Gate
            self.num_total_heads,                     # Sink
        ]
        self.split_sizes = [s // self.tp_size for s in output_sizes]
        self.kvqr = MergedColumnParallelLinear(
            self.hidden_size,
            output_sizes,
            bias=config.q_bias,
            prefix=_add_prefix("kvqr", prefix),
        )
        self._kvqr_pad = (8 - (sum(self.split_sizes) % 8)) % 8
        self._kvqr_split_all = [*self.split_sizes, self._kvqr_pad] if self._kvqr_pad else list(self.split_sizes)
        self._kvqr_split_q = [*self.split_sizes[2:], self._kvqr_pad] if self._kvqr_pad else list(self.split_sizes[2:])
        self.wo_ud = RowParallelLinear(
            self.num_total_heads * self.head_dim,
            self.hidden_size,
            bias=config.o_bias,
            reduce_results=False,
            prefix=_add_prefix("wo_ud", prefix),
        )
        self.register_buffer("_kvqr_s8", torch.empty(0, dtype=torch.float16))
        self.register_buffer("_wo_s8", torch.empty(0, dtype=torch.float16))

        kv_dim = self.num_tp_kv_heads * self.head_dim
        self.k_sconv = Inkling2ShortConvolution(
            kv_dim,
            config.sconv_kernel_size,
            is_kv=True,
            stream_offset=0,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            is_dynamic=not is_local,
            dynamic_input_size=None if is_local else self.hidden_size,
            n_heads=self.num_tp_kv_heads,
        )
        self.v_sconv = Inkling2ShortConvolution(
            kv_dim,
            config.sconv_kernel_size,
            is_kv=True,
            stream_offset=1,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            is_dynamic=not is_local,
            dynamic_input_size=None if is_local else self.hidden_size,
            n_heads=self.num_tp_kv_heads,
        )

        self.q_l2_clip = QKL2Clip(
            self.head_dim,
            config.qk_l2_clip_threshold,
            config.rms_norm_eps,
            self.num_tp_heads,
            learnable_scale=True,
            tp_rank=self.tp_rank,
        )
        self.k_l2_clip = QKL2Clip(
            self.head_dim,
            config.qk_l2_clip_threshold,
            config.rms_norm_eps,
            self.num_tp_kv_heads,
            learnable_scale=False,
            tp_rank=self.tp_rank,
        )
        self.rel_l2_clip = QKL2Clip(
            self.d_rel,
            config.rel_l2_clip_threshold,
            config.rms_norm_eps,
            self.num_tp_heads,
            learnable_scale=True,
            tp_rank=self.tp_rank,
        )
        self.v_norm = (
            Inkling2RMSNorm(
                self.head_dim,
                config.rms_norm_eps,
                elementwise_affine=False,
            )
            if config.use_value_norm_no_gamma
            else None
        )
        self.rel_logits_proj = RelLogitsProj(self.d_rel, self.rel_extent)

        # Build RadixAttention cache descriptors per pass visit
        num_passes = (
            int(config.loop_config["num_passes"])
            if (config.loop_config is not None and layer_id in config.loop_core_layers and not config.loop_share_cache)
            else 1
        )
        self.radix_attns = nn.ModuleList(
            [
                RadixAttention(
                    self.num_tp_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_tp_kv_heads,
                    layer_id=config.cache_layer_id(layer_id, p),
                    sliding_window_size=self.sliding_window_size,
                    prefix=_add_prefix(f"attn_{p}", prefix),
                )
                for p in range(num_passes)
            ]
        )

    def prepare_weights(self) -> None:
        self.k_sconv.prepare_weights()
        self.v_sconv.prepare_weights()
        self.rel_logits_proj._proj_t = self.rel_logits_proj.proj.data.t().contiguous()
        # Pad kvqr output rows to multiple of 8 so Volta cuBLAS stays in HMMA Tensor Cores (1.9x faster!)
        if self._kvqr_pad > 0 and self.kvqr.weight.shape[0] == sum(self.split_sizes):
            self.kvqr.weight.data = F.pad(self.kvqr.weight.data, (0, 0, 0, self._kvqr_pad)).contiguous()
            if self.kvqr.bias is not None:
                self.kvqr.bias.data = F.pad(self.kvqr.bias.data, (0, self._kvqr_pad)).contiguous()
        if _w8a16_enabled():
            if self.kvqr.weight.dtype == torch.float16:
                w8, s8 = quantize_w8_u8(self.kvqr.weight.data)
                self.kvqr.weight = nn.Parameter(w8, requires_grad=False)
                self._kvqr_s8 = s8
            if self.wo_ud.weight.dtype == torch.float16:
                w8, s8 = quantize_w8_u8(self.wo_ud.weight.data)
                self.wo_ud.weight = nn.Parameter(w8, requires_grad=False)
                self._wo_s8 = s8

    def _project_sources(self, sources: AttentionSources):
        w = self.kvqr.weight
        ws = self._kvqr_s8 if (w.dtype == torch.uint8 and self._kvqr_s8.numel() > 0) else None
        b = self.kvqr.bias
        M = sources.q.shape[0]
        if sources.q is sources.k and sources.q is sources.v:
            if 0 < M <= 64 and sources.q.dtype == torch.float16:
                proj = dense_fp16(sources.q, w, b, w_scale=ws)
            else:
                wf = dequant_u8_to_f16(w, ws) if ws is not None else w
                proj = F.linear(sources.q, wf, b)
            parts = proj.split(self._kvqr_split_all, dim=-1)
            k, v, q, r, gate, sinks = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            return q, k, v, r, gate, sinks
        sk = self.split_sizes[QKVR_SHARD_K]
        sv = self.split_sizes[QKVR_SHARD_V]
        skv = sk + sv
        if 0 < M <= 128 and sources.q.dtype == torch.float16 and (sk % 16 == 0) and (sv % 16 == 0):
            proj = dense_fp16(sources.q, w, b, x_k=sources.k, x_v=sources.v, sk=sk, skv=skv, w_scale=ws)
            parts = proj.split(self._kvqr_split_all, dim=-1)
            k, v, q, r, gate, sinks = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            return q, k, v, r, gate, sinks
        wf = dequant_u8_to_f16(w, ws) if ws is not None else w
        k = F.linear(sources.k, wf[:sk], None if b is None else b[:sk])
        v = F.linear(sources.v, wf[sk:skv], None if b is None else b[sk:skv])
        qrgs = F.linear(sources.q, wf[skv:], None if b is None else b[skv:])
        parts = qrgs.split(self._kvqr_split_q, dim=-1)
        q, r, gate, sinks = parts[0], parts[1], parts[2], parts[3]
        return q, k, v, r, gate, sinks

    def forward(
        self,
        hidden_states: torch.Tensor | AttentionSources,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        sconv_pool: Inkling2ShortConvPool,
        *,
        pass_idx: int = 0,
        visit_id: int = 0,
        global_tau: Optional[torch.Tensor] = None,
        swa_out_cache_loc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sources = (
            AttentionSources(hidden_states, hidden_states, hidden_states)
            if isinstance(hidden_states, torch.Tensor)
            else hidden_states
        )
        q, k, v, r, gate, sinks = self._project_sources(sources)
        tokens = q.shape[0]
        if tokens == 0:
            return q.new_empty((0, self.hidden_size))

        fmode = forward_batch.forward_mode
        is_dec = fmode.is_decode_or_idle()
        fuse_kv_sconv = (
            is_dec
            and sconv_pool.mode == 0
            and not self.k_sconv.is_dynamic
            and not self.v_sconv.is_dynamic
            and q.dtype == torch.float16
            and _load_ext() is not None
        )
        if fuse_kv_sconv:
            if self.k_sconv._weight_2d_cache is None:
                self.k_sconv.prepare_weights()
            if self.v_sconv._weight_2d_cache is None:
                self.v_sconv.prepare_weights()
            k_sw = self.k_sconv._weight_2d_cache
            k_scache = sconv_pool.kv_cache[2 * visit_id + self.k_sconv.stream_offset]
            v_sw = self.v_sconv._weight_2d_cache
            v_scache = sconv_pool.kv_cache[2 * visit_id + self.v_sconv.stream_offset]
            sconv_req_slots = sconv_pool.req_slots
        else:
            k = self.k_sconv(
                k, sconv_pool, visit_id, dynamic_input=None if self.is_local else sources.k
            )
            v = self.v_sconv(
                v, sconv_pool, visit_id, dynamic_input=None if self.is_local else sources.v
            )
            k_sw = k_scache = v_sw = v_scache = sconv_req_slots = None

        tau = None
        if (not self.is_local) and (self.log_scaling_n_floor is not None):
            if global_tau is not None:
                tau = global_tau
            else:
                eff_n = (positions.to(torch.float32) + 1.0) / float(self.log_scaling_n_floor)
                tau = 1.0 + self.log_scaling_alpha * torch.log(torch.clamp(eff_n, min=1.0))

        radix_attn = self.radix_attns[min(pass_idx, len(self.radix_attns) - 1)]
        attn_backend = get_attn_backend()
        kv_pool = attn_backend.token_to_kv_pool
        k_buf = kv_pool.get_key_buffer(radix_attn.layer_id)
        v_buf = kv_pool.get_value_buffer(radix_attn.layer_id)
        k_descale = radix_attn.k_scale_float if radix_attn.k_scale is not None else 1.0
        v_descale = radix_attn.v_scale_float if radix_attn.v_scale is not None else 1.0

        can_fuse_kv = (
            k_buf.ndim == 3
            and k_buf.dtype in (torch.float16, torch.float8_e5m2, torch.uint8)
            and k_buf.stride(-1) == 1
            and v_buf.stride(-1) == 1
        )
        cache_loc = None
        if can_fuse_kv:
            if self.is_local:
                cache_loc = swa_out_cache_loc if swa_out_cache_loc is not None else (
                    kv_pool.translate_loc_from_full_to_swa(forward_batch.out_cache_loc)
                    if hasattr(kv_pool, "translate_loc_from_full_to_swa")
                    else forward_batch.out_cache_loc
                )
            else:
                cache_loc = forward_batch.out_cache_loc

        # Single fused CUDA C++ kernel: optional static kv_sconv + Q/K/R L2-clip + V RMSNorm + tau + KV cache scatter!
        q, k, v, r = qkvr_norm_clip(
            q, k, v, r,
            self.q_l2_clip.scale,
            self.rel_l2_clip.scale,
            tau,
            self.num_tp_heads,
            self.num_tp_kv_heads,
            self.q_l2_clip.threshold,
            self.rel_l2_clip.threshold,
            self.q_l2_clip.eps,
            self.v_norm is not None,
            k_buf=k_buf if can_fuse_kv else None,
            v_buf=v_buf if can_fuse_kv else None,
            cache_loc=cache_loc,
            k_inv_scale=(1.0 / k_descale) if k_descale != 1.0 else 1.0,
            v_inv_scale=(1.0 / v_descale) if v_descale != 1.0 else 1.0,
            write_dense_kv=(not is_dec) or (not can_fuse_kv),
            k_sw=k_sw,
            k_scache=k_scache,
            v_sw=v_sw,
            v_scache=v_scache,
            req_slots=sconv_req_slots,
        )
        if not can_fuse_kv:
            kv_pool.set_kv_buffer(
                radix_attn,
                forward_batch.out_cache_loc,
                k,
                v,
                radix_attn.k_scale,
                radix_attn.v_scale,
            )

        meta = attn_backend.forward_metadata
        kv_indptr = meta.window_kv_indptr if self.is_local else meta.kv_indptr
        kv_indices = meta.window_kv_indices if self.is_local else meta.kv_indices
        rel_proj_t = self.rel_logits_proj.get_proj_t()

        # Pass strided gate/sinks and on-the-fly (r, rel_proj_t) directly!
        if is_dec:
            attn_out = rel_split_kv_attention_gate_sink(
                q, k, v, k_buf, v_buf, r, rel_proj_t, gate, sinks,
                None, kv_indptr, kv_indices, 1, self.scaling,
                is_decode=True,
                window=self.sliding_window_size,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        elif fmode.is_target_verify() or (meta.max_extend_len is not None and meta.max_extend_len <= 16):
            max_ext = sconv_pool.cur_verify_width if fmode.is_target_verify() else int(meta.max_extend_len)
            attn_out = rel_split_kv_attention_gate_sink(
                q, k, v, k_buf, v_buf, r, rel_proj_t, gate, sinks,
                meta.qo_indptr, kv_indptr, kv_indices, max_ext, self.scaling,
                is_decode=False,
                window=self.sliding_window_size,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        else:
            attn_out = rel_extend_attention_gate_sink(
                q, k, v, k_buf, v_buf, r, rel_proj_t, gate, sinks,
                meta.qo_indptr, kv_indptr, kv_indices, int(meta.max_extend_len), self.scaling,
                window=self.sliding_window_size,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        wo_w = self.wo_ud.weight
        wo_s = self._wo_s8 if (wo_w.dtype == torch.uint8 and self._wo_s8.numel() > 0) else None
        if 0 < tokens <= 128 and attn_out.dtype == torch.float16 and self.wo_ud.bias is None and wo_w.dtype in (torch.float16, torch.uint8):
            out = dense_fp16(attn_out, wo_w, w_scale=wo_s)
        elif wo_s is not None:
            out = F.linear(attn_out, dequant_u8_to_f16(wo_w, wo_s), self.wo_ud.bias)
        else:
            out = self.wo_ud(attn_out)[0]
        return _inkling2_all_reduce(out)


class Inkling2Gate(nn.Module):
    def __init__(self, config: Inkling2ModelConfig):
        super().__init__()
        self.topk = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size, dtype=torch.float16),
            requires_grad=False,
        )
        self.bias = (
            nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            if config.use_gate_bias
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return router_topk8_sm70(x, self.weight, self.bias, self.topk, self.route_scale)


class Inkling2Experts(nn.Module):
    _WORKSPACES: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}

    def __init__(
        self,
        config: Inkling2ModelConfig,
        num_experts: int,
        checkpoint_prefix: str,
        quant_config: Optional[Inkling2QuantConfig],
    ):
        super().__init__()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_experts = num_experts
        self.hidden_size = config.hidden_size
        self.global_intermediate = config.intermediate_size
        assert self.global_intermediate % self.tp_size == 0
        self.intermediate = self.global_intermediate // self.tp_size
        assert self.intermediate % 32 == 0, f"I_tp={self.intermediate} must be multiple of 32"
        self.top_k = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap

        self.is_nvfp4 = (
            quant_config is not None
            and (checkpoint_prefix + "w13_weight") in quant_config.nvfp4_weights
        )
        self.is_mxfp8 = (
            quant_config is not None
            and (checkpoint_prefix + "w13_weight") in quant_config.mxfp8_weights
        )
        assert self.is_nvfp4 or self.is_mxfp8, f"Expected NVFP4 or MXFP8 experts at {checkpoint_prefix}"

        for name, n_out, k_in in (
            ("w13", 2 * self.intermediate, self.hidden_size),
            ("w2", self.hidden_size, self.intermediate),
        ):
            w_shape = (
                (self.num_experts, n_out, k_in // 2)
                if self.is_nvfp4
                else (self.num_experts, n_out, k_in)
            )
            w_dtype = torch.uint8 if self.is_nvfp4 else torch.float8_e4m3fn
            w_param = nn.Parameter(torch.empty(w_shape, dtype=w_dtype), requires_grad=False)
            self.register_parameter(name + "_weight", w_param)
            set_weight_attrs(w_param, {"weight_loader": partial(self._load_tp_shard, is_w13=(name == "w13"), is_scale=False)})

            block_size = 16 if self.is_nvfp4 else 32
            s_dtype = torch.float8_e4m3fn if self.is_nvfp4 else torch.uint8
            s_param = nn.Parameter(
                torch.empty((self.num_experts, n_out, k_in // block_size), dtype=s_dtype),
                requires_grad=False,
            )
            self.register_parameter(name + "_scale", s_param)
            set_weight_attrs(s_param, {"weight_loader": partial(self._load_tp_shard, is_w13=(name == "w13"), is_scale=True)})

            if self.is_nvfp4:
                amax_param = nn.Parameter(
                    torch.empty((self.num_experts,), dtype=torch.float32), requires_grad=False
                )
                denom_param = nn.Parameter(
                    torch.empty((1,), dtype=torch.float32), requires_grad=False
                )
                self.register_parameter(name + "_amax", amax_param)
                self.register_parameter(name + "_outer_scale_denominator", denom_param)
                set_weight_attrs(amax_param, {"weight_loader": self._load_replicated})
                set_weight_attrs(denom_param, {"weight_loader": self._load_replicated})

        self._w13_gs: Optional[torch.Tensor] = None
        self._w2_gs: Optional[torch.Tensor] = None

    def _load_replicated(self, param: nn.Parameter, loaded: torch.Tensor):
        assert tuple(loaded.shape) == tuple(param.shape), f"{loaded.shape} != {param.shape}"
        param.data.copy_(loaded)

    def _load_tp_shard(self, param: nn.Parameter, loaded: torch.Tensor, *, is_w13: bool, is_scale: bool):
        if self.tp_size == 1:
            assert tuple(loaded.shape) == tuple(param.shape), f"{loaded.shape} != {param.shape}"
            param.data.copy_(loaded)
            return
        if is_w13:
            # Inkling-2 w13 is pairwise interleaved (g0, u0, g1, u1, ...) along dim=1!
            part = loaded.narrow(1, 2 * self.tp_rank * self.intermediate, 2 * self.intermediate)
            assert tuple(part.shape) == tuple(param.shape), f"{part.shape} != {param.shape}"
            param.data.copy_(part)
        else:
            # w2: loaded [E, H, I_global / div] -> slice along dim=2
            shard_cols = param.shape[2]
            part = loaded.narrow(2, self.tp_rank * shard_cols, shard_cols)
            assert tuple(part.shape) == tuple(param.shape), f"{part.shape} != {param.shape}"
            param.data.copy_(part)

    def prepare_weights(self) -> None:
        ext = load_moe_ext()
        assert ext is not None, "sm70_inkling2_moe_ext failed to load"
        # Idempotent: .v100w loads already-repacked 5D int32 weights directly!
        if self.w13_weight.ndim != 5:
            if self.is_nvfp4:
                q13, s13 = ext.repack_nvfp4(self.w13_weight.data.contiguous(), self.w13_scale.data.contiguous(), True)
                q2, s2 = ext.repack_nvfp4(self.w2_weight.data.contiguous(), self.w2_scale.data.contiguous(), False)
            else:
                q13, s13 = ext.repack_mxfp8(self.w13_weight.data.contiguous(), self.w13_scale.data.contiguous(), True)
                q2, s2 = ext.repack_mxfp8(self.w2_weight.data.contiguous(), self.w2_scale.data.contiguous(), False)
            self.w13_weight.data = q13
            self.w13_scale.data = s13
            self.w2_weight.data = q2
            self.w2_scale.data = s2
        if self.is_nvfp4:
            self._w13_gs = (128.0 * self.w13_amax.data / self.w13_outer_scale_denominator.data).contiguous()
            self._w2_gs = (128.0 * self.w2_amax.data / self.w2_outer_scale_denominator.data).contiguous()

    def _get_workspace(self, M: int, device: torch.device):
        capturing = torch.cuda.is_current_stream_capturing()
        # Cap prefill chunk workspace for 16GB V100 safety (w2_routes at M=4096 is 151 MiB, at M=2048 is 75 MiB)
        cap_m = M if capturing else max(128, 1 << (M - 1).bit_length())
        key = (device, -M if capturing else 0)
        ws = self._WORKSPACES.get(key)
        if ws is None or ws[1].shape[0] < cap_m or ws[2].shape[0] < cap_m * self.top_k:
            max_tiles_2 = (cap_m * self.top_k + 1) // 2 + self.num_experts
            max_tiles_64 = (cap_m * self.top_k + 63) // 64 + self.num_experts
            sr_len = max(max_tiles_2 * 2, max_tiles_64 * 64)
            with torch.inference_mode(False):
                inter = torch.empty((cap_m * self.top_k, self.intermediate), dtype=torch.float16, device=device)
                accum = torch.empty((cap_m, self.hidden_size), dtype=torch.float32, device=device)
                w2r = torch.empty((cap_m * self.top_k, self.hidden_size), dtype=torch.float16, device=device)
                sr = torch.empty((sr_len,), dtype=torch.int32, device=device)
                te = torch.empty((max_tiles_2,), dtype=torch.int32, device=device)
                tt = torch.empty((1,), dtype=torch.int32, device=device)
            ws = (inter, accum, w2r, sr, te, tt)
            self._WORKSPACES[key] = ws
        return ws

    def forward(self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        if M == 0:
            return x
        if self.w13_weight.ndim != 5:
            self.prepare_weights()
        x_c = x if x.is_contiguous() else x.contiguous()
        out = torch.empty_like(x_c)
        ext = load_moe_ext()
        # Chunk very large prefills (e.g. >4096, or >2048 on <=17GB cap) to keep w2_routes VRAM lean
        vram_cap_gib = float(os.environ.get("SGLANG_V100_VRAM_CAP_GIB", "0") or 0)
        max_chunk = 2048 if (0 < vram_cap_gib <= 17.0) else 4096
        if M > max_chunk and not torch.cuda.is_current_stream_capturing():
            inter, accum, w2r, sr, te, tt = self._get_workspace(max_chunk, x.device)
            for m0 in range(0, M, max_chunk):
                m1 = min(m0 + max_chunk, M)
                cm = m1 - m0
                ext.moe_forward_tp(
                    x_c[m0:m1],
                    self.w13_weight, self.w13_scale, self._w13_gs,
                    self.w2_weight, self.w2_scale, self._w2_gs,
                    ids[m0:m1].contiguous(), weights[m0:m1].contiguous(),
                    inter[: cm * self.top_k], accum[:cm], w2r[: cm * self.top_k],
                    sr, te, tt, out[m0:m1],
                    self.is_nvfp4, self.gate_cap, self.up_cap, -1,
                )
        else:
            inter, accum, w2r, sr, te, tt = self._get_workspace(M, x.device)
            ext.moe_forward_tp(
                x_c,
                self.w13_weight, self.w13_scale, self._w13_gs,
                self.w2_weight, self.w2_scale, self._w2_gs,
                ids, weights,
                inter[: M * self.top_k], accum[:M], w2r[: M * self.top_k],
                sr, te, tt, out,
                self.is_nvfp4, self.gate_cap, self.up_cap, -1,
            )
        return _inkling2_all_reduce(out)


class Inkling2MoE(nn.Module):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        prefix: str,
        quant_config: Optional[Inkling2QuantConfig],
    ):
        super().__init__()
        self.gate = Inkling2Gate(config)
        ckpt_prefix = f"model.llm.layers.{layer_id}.mlp.experts."
        self.experts = Inkling2Experts(
            config, config.n_routed_experts, ckpt_prefix, quant_config
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        weights, ids = self.gate(x)
        return self.experts(x, weights, ids)


class Inkling2MessageController(nn.Module):
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * width, dtype=torch.float16))
        self.gain_weight = nn.Parameter(torch.empty(width, rank, dtype=torch.float16))
        self.forget_weight = nn.Parameter(torch.empty(width, rank, dtype=torch.float16))


class LoopMessageBank:
    def __init__(self, blocks: list[torch.Tensor], scaled_queries: torch.Tensor):
        self.blocks = [
            b if (b.dtype in (torch.float32, torch.float16) and b.is_contiguous()) else (
                b.contiguous() if b.dtype == torch.float16 else b.float().contiguous()
            )
            for b in blocks
        ]
        self.scaled_queries = scaled_queries

    def mix_3d(
        self,
        core_offset: int,
        dest_3d: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        side: Literal["attn", "mlp"],
        *,
        norm_weights: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-6,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        rows = _SIDE_ROWS[side]
        msgs_3d = block_attn_res(
            self.blocks[:-1],
            self.blocks[-1],
            self.scaled_queries[core_offset, rows],
            normalize_values=True,
            out_dtype=torch.float16,
        )
        if len(weights) == 4:
            down, gf, down_s, gf_s = weights
            ds_r = down_s[rows]
            gs_r = gf_s[rows]
        else:
            down, gf = weights
            ds_r = gs_r = None
        return message_controllers_3d(
            dest_3d,
            msgs_3d,
            down[rows],
            gf[rows],
            None,
            norm_weights=norm_weights,
            norm_eps=norm_eps,
            out_dtype=out_dtype,
            down_scale=ds_r,
            gf_scale=gs_r,
        )


class Inkling2AttnRes(nn.Module):
    def __init__(
        self,
        n_layers: int,
        hidden_dim: int,
        n_layers_per_attn_res_block: int,
        local_layer_ids: list[int],
        normalize_values: bool = True,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self.local_layer_ids = set(local_layer_ids)
        self.normalize_values = normalize_values
        self.attn_queries = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(
                        hidden_dim if i in self.local_layer_ids else (3, hidden_dim),
                        dtype=torch.float32,
                    )
                )
                for i in range(1, n_layers)
            ]
        )
        self.mlp_queries = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
                for _ in range(n_layers)
            ]
        )
        self.output_query = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
        self._scaled_queries: Optional[list[torch.Tensor]] = None

    def scale_queries(self) -> None:
        scale = self.hidden_dim**-0.5
        raw = [*self.attn_queries, *self.mlp_queries, self.output_query]
        if self._scaled_queries is None:
            self._scaled_queries = [q.data.float() * scale for q in raw]
        else:
            for dst, q in zip(self._scaled_queries, raw):
                dst.copy_(q.data.float() * scale)

    def scaled_query(self, kind: str, layer_idx: int) -> torch.Tensor:
        if self._scaled_queries is None:
            self.scale_queries()
        n_attn = len(self.attn_queries)
        if kind == "attn":
            return self._scaled_queries[layer_idx - 1]
        if kind == "mlp":
            return self._scaled_queries[n_attn + layer_idx]
        return self._scaled_queries[-1]

    def is_block_boundary(self, layer_idx: int) -> bool:
        return layer_idx % self.n_layers_per_attn_res_block == 0


class Inkling2AttnResState:
    def __init__(
        self,
        attn_res: Inkling2AttnRes,
        partial: torch.Tensor,
        blocks: Optional[list[torch.Tensor]] = None,
    ):
        self.attn_res = attn_res
        self.partial = partial.clone() if partial.dtype == torch.float32 else partial.float()
        self.blocks: list[torch.Tensor] = list(blocks) if blocks is not None else []

    def finalize_layer(self, layer_idx: int, attn_out: torch.Tensor, mlp_out: torch.Tensor) -> None:
        if self.attn_res.is_block_boundary(layer_idx):
            self.blocks.append(self.partial.half() if _fp16_blocks_enabled() else self.partial)
            self.partial = finalize_layer(self.partial, attn_out, mlp_out, True)
        else:
            self.partial = finalize_layer(self.partial, attn_out, mlp_out, False)


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: Optional[Inkling2QuantConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.is_local = layer_id in config.local_layer_ids
        self.attn = Inkling2Attention(
            config, layer_id, self.is_local, prefix=_add_prefix("attn", prefix)
        )
        self.mlp = Inkling2MoE(
            config, layer_id, _add_prefix("mlp", prefix), quant_config
        )
        norm_names = (
            ("attn_norm",)
            if self.is_local
            else ("q_input_norm", "k_input_norm", "v_input_norm")
        )
        for name in (*norm_names, "mlp_norm"):
            setattr(
                self,
                name,
                Inkling2RMSNorm(
                    config.hidden_size,
                    config.rms_norm_eps,
                    pre_affine=config.pre_norm_pre_affine,
                    output_dtype=torch.float16,
                ),
            )
        self.attn_sconv = Inkling2ShortConvolution(
            config.hidden_size,
            config.sconv_kernel_size,
            is_kv=False,
            stream_offset=0,
        )
        self.mlp_sconv = Inkling2ShortConvolution(
            config.hidden_size,
            config.sconv_kernel_size,
            is_kv=False,
            stream_offset=1,
        )
        self.controllers = (
            nn.ModuleDict(
                {
                    m: Inkling2MessageController(
                        config.hidden_size, int(config.loop_config["gate_rank"])
                    )
                    for m in ("attn", "mlp", "k", "v")
                }
            )
            if layer_id in config.loop_core_layers
            else None
        )
        self.controller_weights: Optional[tuple[torch.Tensor, ...]] = None
        self._qkv_norm_weight: Optional[torch.Tensor] = None
        if self.controllers is not None:
            self.register_buffer("_ctrl_dn_w", torch.empty(0, dtype=torch.uint8))
            self.register_buffer("_ctrl_dn_s", torch.empty(0, dtype=torch.float16))
            self.register_buffer("_ctrl_gf_w", torch.empty(0, dtype=torch.uint8))
            self.register_buffer("_ctrl_gf_s", torch.empty(0, dtype=torch.float16))

    def prepare_layer(self) -> None:
        self.attn.prepare_weights()
        self.mlp.experts.prepare_weights()
        self.attn_sconv.prepare_weights()
        self.mlp_sconv.prepare_weights()
        if not self.is_local:
            stacked_w = torch.stack(
                [
                    self.q_input_norm.weight.data,
                    self.k_input_norm.weight.data,
                    self.v_input_norm.weight.data,
                ]
            ).contiguous()
            if self._qkv_norm_weight is None:
                self._qkv_norm_weight = stacked_w
            else:
                self._qkv_norm_weight.copy_(stacked_w)
        if self.controllers is not None:
            if _w8a16_enabled():
                if self._ctrl_dn_w.numel() == 0:
                    down_w = torch.stack(
                        [self.controllers[m].down_weight.data for m in CONTROLLER_MODULES]
                    ).contiguous()
                    gf_w = torch.stack(
                        [
                            torch.cat((self.controllers[m].gain_weight.data, self.controllers[m].forget_weight.data), dim=0)
                            for m in CONTROLLER_MODULES
                        ]
                    ).contiguous()
                    dn_u8, dn_s8 = quantize_w8_u8(down_w)
                    gf_u8, gf_s8 = quantize_w8_u8(gf_w)
                    self._ctrl_dn_w = dn_u8
                    self._ctrl_dn_s = dn_s8
                    self._ctrl_gf_w = gf_u8
                    self._ctrl_gf_s = gf_s8
                    for m in CONTROLLER_MODULES:
                        c = self.controllers[m]
                        c.down_weight.data = torch.empty(0, dtype=torch.float16)
                        c.gain_weight.data = torch.empty(0, dtype=torch.float16)
                        c.forget_weight.data = torch.empty(0, dtype=torch.float16)
                self.controller_weights = (self._ctrl_dn_w, self._ctrl_gf_w, self._ctrl_dn_s, self._ctrl_gf_s)
            else:
                down_w = torch.stack(
                    [self.controllers[m].down_weight.data for m in CONTROLLER_MODULES]
                ).contiguous()
                gf_w = torch.stack(
                    [
                        torch.cat((self.controllers[m].gain_weight.data, self.controllers[m].forget_weight.data), dim=0)
                        for m in CONTROLLER_MODULES
                    ]
                ).contiguous()
                if self.controller_weights is None:
                    self.controller_weights = (down_w, gf_w)
                else:
                    self.controller_weights[0].copy_(down_w)
                    self.controller_weights[1].copy_(gf_w)

    def _compute_attn_input(
        self,
        state: Inkling2AttnResState,
        messages: Optional[LoopMessageBank],
    ) -> torch.Tensor | AttentionSources:
        if not state.blocks:
            if self.is_local:
                return self.attn_norm(state.partial)
            return AttentionSources(
                self.q_input_norm(state.partial),
                self.k_input_norm(state.partial),
                self.v_input_norm(state.partial),
            )
        attn_q = state.attn_res.scaled_query("attn", self.layer_id)
        if messages is None:
            norm_w = self.attn_norm.weight if self.is_local else self._qkv_norm_weight
            norm_eps = self.attn_norm.eps if self.is_local else self.q_input_norm.eps
            out = block_attn_res(
                state.blocks,
                state.partial,
                attn_q,
                normalize_values=state.attn_res.normalize_values,
                norm_weights=norm_w,
                norm_eps=norm_eps,
                out_dtype=torch.float16,
            )
            if self.is_local:
                return out[0]
            return AttentionSources(*out.unbind(0))

        raw_3d = block_attn_res(
            state.blocks,
            state.partial,
            attn_q,
            normalize_values=state.attn_res.normalize_values,
            out_dtype=torch.float16,
        )
        core_off = self.layer_id - self.config.loop_core_layers.start
        norm_w = self.attn_norm.weight if self.is_local else self._qkv_norm_weight
        norm_eps = self.attn_norm.eps if self.is_local else self.q_input_norm.eps
        normed = messages.mix_3d(
            core_off,
            raw_3d,
            self.controller_weights,
            "attn",
            norm_weights=norm_w,
            norm_eps=norm_eps,
            out_dtype=torch.float16,
        )
        return AttentionSources(*normed.unbind(0))

    def _compute_mlp_input(
        self,
        state: Inkling2AttnResState,
        attention: torch.Tensor,
        messages: Optional[LoopMessageBank],
    ) -> torch.Tensor:
        is_bdy = state.attn_res.is_block_boundary(self.layer_id)
        mlp_blocks = [*state.blocks, state.partial] if is_bdy else state.blocks
        mlp_partial = attention if is_bdy else (state.partial, attention)
        mlp_q = state.attn_res.scaled_query("mlp", self.layer_id)

        if messages is None:
            return block_attn_res(
                mlp_blocks,
                mlp_partial,
                mlp_q,
                normalize_values=state.attn_res.normalize_values,
                norm_weights=self.mlp_norm.weight,
                norm_eps=self.mlp_norm.eps,
                out_dtype=torch.float16,
            )[0]

        raw_mlp_3d = block_attn_res(
            mlp_blocks,
            mlp_partial,
            mlp_q,
            normalize_values=state.attn_res.normalize_values,
            out_dtype=torch.float16,
        )
        core_off = self.layer_id - self.config.loop_core_layers.start
        return messages.mix_3d(
            core_off,
            raw_mlp_3d,
            self.controller_weights,
            "mlp",
            norm_weights=self.mlp_norm.weight,
            norm_eps=self.mlp_norm.eps,
            out_dtype=torch.float16,
        )[0]

    def forward(
        self,
        state: Inkling2AttnResState,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        sconv_pool: Inkling2ShortConvPool,
        *,
        pass_idx: int = 0,
        messages: Optional[LoopMessageBank] = None,
        global_tau: Optional[torch.Tensor] = None,
        swa_out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        visit_id = self.config.conv_layer_id(self.layer_id, pass_idx)
        attn_in = self._compute_attn_input(state, messages)
        attn_out = self.attn(
            attn_in,
            positions,
            forward_batch,
            sconv_pool,
            pass_idx=pass_idx,
            visit_id=visit_id,
            global_tau=global_tau,
            swa_out_cache_loc=swa_out_cache_loc,
        )
        attn_out = self.attn_sconv(attn_out, sconv_pool, visit_id)
        mlp_in = self._compute_mlp_input(state, attn_out, messages)
        mlp_out = self.mlp(mlp_in)
        self.mlp_sconv.forward_finalize(mlp_out, sconv_pool, visit_id, attn_out, state, self.layer_id)


class Inkling2LogitsProcessor(LogitsProcessor):
    def __init__(self, config: Inkling2ModelConfig):
        super().__init__(config)
        self.unpadded_vocab_size = int(config.unpadded_vocab_size)

    def _can_use_greedy_tp_top1(self, hidden_states, lm_head, logits_metadata) -> bool:
        # 30*tanh(x/30) is strictly monotonically increasing, so greedy argmax is invariant!
        saved_cap = self.final_logit_softcapping
        self.final_logit_softcapping = None
        try:
            return super()._can_use_greedy_tp_top1(hidden_states, lm_head, logits_metadata)
        finally:
            self.final_logit_softcapping = saved_cap

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
        if (
            embedding_bias is None
            and not self.use_fp32_lm_head
            and hasattr(lm_head, "weight")
            and not hasattr(lm_head, "apply_lora")
            and 0 < hidden_states.shape[0] <= 16
            and hidden_states.dtype == torch.float16
        ):
            w8 = getattr(lm_head, "_w8_u8", None)
            s8 = getattr(lm_head, "_w8_s8", None)
            if w8 is not None and s8 is not None and w8.numel() > 0:
                return dense_fp16(hidden_states, w8, w_scale=s8)
            if lm_head.weight.dtype == torch.float16:
                return dense_fp16(hidden_states, lm_head.weight)
        return super()._compute_lm_head(hidden_states, lm_head, embedding_bias)

    def _get_greedy_tp_top1(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
    ) -> torch.Tensor:
        shard = lm_head.shard_indices
        valid_rows = max(
            0,
            min(
                int(shard.num_org_elements),
                self.unpadded_vocab_size - int(shard.org_vocab_start_index),
            ),
        )
        if valid_rows > 0:
            if 0 < hidden_states.shape[0] <= 16 and hidden_states.dtype == torch.float16:
                w8 = getattr(lm_head, "_w8_u8", None)
                s8 = getattr(lm_head, "_w8_s8", None)
                if w8 is not None and s8 is not None and w8.numel() > 0:
                    local_logits = dense_fp16(hidden_states, w8[:valid_rows], w_scale=s8[:valid_rows])
                elif lm_head.weight.dtype == torch.float16:
                    local_logits = dense_fp16(hidden_states, lm_head.weight[:valid_rows])
                else:
                    local_logits = torch.matmul(hidden_states, lm_head.weight[:valid_rows].T)
            else:
                local_logits = torch.matmul(hidden_states, lm_head.weight[:valid_rows].T)
            local_values, local_indices = torch.max(local_logits, dim=-1)
            global_ids = local_indices + int(shard.org_vocab_start_index)
        else:
            local_values = torch.full(
                (hidden_states.shape[0],), float("-inf"), dtype=torch.float16, device=hidden_states.device
            )
            global_ids = torch.zeros(
                (hidden_states.shape[0],), dtype=torch.int64, device=hidden_states.device
            )
        return _inkling2_tp_top1_gather(
            local_values, global_ids, int(get_tensor_model_parallel_world_size())
        )

    def _get_logits(self, hidden_states, lm_head, logits_metadata):
        logits = super()._get_logits(hidden_states, lm_head, logits_metadata)
        if logits.shape[-1] > self.unpadded_vocab_size:
            logits[..., self.unpadded_vocab_size :] = float("-inf")
        return logits


class Inkling2CausalLLM(nn.Module):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        quant_config: Optional[Inkling2QuantConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layers_to_capture: list[int] = []
        self.embed_tokens = VocabParallelEmbedding(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=_add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = Inkling2RMSNorm(
            config.hidden_size, config.rms_norm_eps, output_dtype=torch.float16
        )
        self.layers = nn.ModuleList(
            [
                Inkling2DecoderLayer(
                    config, i, quant_config, _add_prefix(f"layers.{i}", prefix)
                )
                for i in range(config.physical_num_hidden_layers)
            ]
        )
        self.attn_res = Inkling2AttnRes(
            config.physical_num_hidden_layers,
            config.hidden_size,
            config.n_layers_per_attn_res_block,
            config.local_layer_ids,
            config.attn_res_normalize_values,
        )
        if config.loop_config is not None:
            shape = (2 * len(config.loop_core_layers), config.hidden_size)
            self.middle_cycle_cross_pass_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )
            self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
                torch.zeros(shape, dtype=torch.float32)
            )
        self.loop_scaled_queries: Optional[torch.Tensor] = None
        self.norm = Inkling2RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            pre_affine=config.final_norm_pre_affine,
            output_dtype=torch.float16,
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=_add_prefix("lm_head", prefix),
        )
        self.lm_head.register_buffer("_w8_u8", torch.empty(0, dtype=torch.uint8))
        self.lm_head.register_buffer("_w8_s8", torch.empty(0, dtype=torch.float16))
        self.logits_processor = Inkling2LogitsProcessor(config)
        self.sconv_pool: Optional[Inkling2ShortConvPool] = None

    def get_input_embeddings(self):
        def embed(input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_norm(self.embed_tokens(input_ids))

        embed.weight = self.embed_tokens.weight
        embed.num_embeddings = self.embed_tokens.num_embeddings
        return embed

    def ensure_sconv_pool(self, forward_batch: ForwardBatch) -> Inkling2ShortConvPool:
        if self.sconv_pool is None:
            max_slots = int(get_attn_backend().req_to_token.shape[0])
            kv_dim = (self.config.num_key_value_heads // get_attention_tp_size()) * self.config.head_dim
            # Allocate verify windows (width 8) when DSPARK capture is enabled
            v_width = 8 if self.layers_to_capture else 1
            self.sconv_pool = Inkling2ShortConvPool(
                self.config.num_layer_visits,
                self.config.hidden_size,
                kv_dim,
                max_slots,
                v_width,
                self.lm_head.weight.device,
            )
        return self.sconv_pool

    def prepare_loop(self) -> None:
        self.attn_res.scale_queries()
        for layer in self.layers:
            layer.prepare_layer()
        if _w8a16_enabled() and self.lm_head._w8_u8.numel() == 0 and self.lm_head.weight.dtype == torch.float16:
            w8, s8 = quantize_w8_u8(self.lm_head.weight.data)
            self.lm_head._w8_u8 = w8
            self.lm_head._w8_s8 = s8
        if self.config.loop_config is not None:
            q = self.middle_cycle_cross_pass_queries.data
            kvq = self.middle_cycle_cross_pass_kv_queries.data
            stacked = torch.stack(
                (q[0::2], kvq[0::2], kvq[1::2], q[1::2]), dim=1
            ).float() * (q.shape[-1] ** -0.5)
            stacked = stacked.contiguous()
            if self.loop_scaled_queries is None:
                self.loop_scaled_queries = stacked
            else:
                self.loop_scaled_queries.copy_(stacked)

    def _capture(self, captures: Optional[list[torch.Tensor]], visit: int, state: Inkling2AttnResState):
        if captures is not None and visit in self.layers_to_capture:
            captures.append(state.partial.clamp(-65500.0, 65500.0).to(torch.float16))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden = (
            self.get_input_embeddings()(input_ids)
            if input_embeds is None
            else input_embeds
        )
        captures: Optional[list[torch.Tensor]] = [] if self.layers_to_capture else None
        if hidden.shape[0] == 0:
            if captures is not None:
                for _ in self.layers_to_capture:
                    captures.append(hidden.to(torch.float16))
                return hidden, captures
            return hidden

        sconv_pool = self.ensure_sconv_pool(forward_batch)
        sconv_pool.prepare_step(forward_batch, hidden.shape[0])

        global_tau = None
        if self.config.log_scaling_n_floor is not None:
            eff_n = (positions.to(torch.float32) + 1.0) / float(self.config.log_scaling_n_floor)
            global_tau = 1.0 + self.config.log_scaling_alpha * torch.log(torch.clamp(eff_n, min=1.0))

        kv_pool = get_attn_backend().token_to_kv_pool
        swa_loc = (
            kv_pool.translate_loc_from_full_to_swa(forward_batch.out_cache_loc)
            if hasattr(kv_pool, "translate_loc_from_full_to_swa")
            else forward_batch.out_cache_loc
        )

        state = Inkling2AttnResState(self.attn_res, hidden)
        if self.config.loop_config is None:
            for i, layer in enumerate(self.layers):
                self._capture(captures, i, state)
                layer(state, positions, forward_batch, sconv_pool, global_tau=global_tau, swa_out_cache_loc=swa_loc)
        else:
            core = self.config.loop_core_layers
            num_passes = int(self.config.loop_config["num_passes"])
            for i, layer in enumerate(self.layers[: core.start]):
                self._capture(captures, i, state)
                layer(state, positions, forward_batch, sconv_pool, global_tau=global_tau, swa_out_cache_loc=swa_loc)
            prelude_partial = state.partial
            prelude_blocks = list(state.blocks)
            messages = None
            for pass_idx in range(num_passes):
                if pass_idx > 0:
                    last_blk = state.partial.half() if _fp16_blocks_enabled() else state.partial
                    bank = [*state.blocks[len(prelude_blocks) + 1 :], last_blk]
                    messages = LoopMessageBank(bank, self.loop_scaled_queries)
                    state = Inkling2AttnResState(
                        self.attn_res, prelude_partial, list(prelude_blocks)
                    )
                first_visit = core.start + pass_idx * len(core)
                for offset, layer in enumerate(self.layers[core.start : core.stop]):
                    self._capture(captures, first_visit + offset, state)
                    layer(
                        state,
                        positions,
                        forward_batch,
                        sconv_pool,
                        pass_idx=pass_idx,
                        messages=messages,
                        global_tau=global_tau,
                        swa_out_cache_loc=swa_loc,
                    )
            coda_first_visit = core.start + num_passes * len(core)
            for offset, layer in enumerate(self.layers[core.stop :]):
                self._capture(captures, first_visit := coda_first_visit + offset, state)
                layer(state, positions, forward_batch, sconv_pool, global_tau=global_tau, swa_out_cache_loc=swa_loc)

        sconv_pool.finish_step(forward_batch)

        out_q = self.attn_res.scaled_query("output", 0)
        final_hidden = block_attn_res(
            state.blocks,
            state.partial,
            out_q,
            normalize_values=self.attn_res.normalize_values,
            norm_weights=self.norm.weight,
            norm_eps=self.norm.eps,
            out_dtype=torch.float16,
        )[0]
        if captures is not None:
            captures.append(final_hidden)
            return final_hidden, captures
        return final_hidden


class Inkling2ForConditionalGeneration(nn.Module):
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["model*.safetensors"]

    def __init__(
        self,
        config: Inkling2MMConfig,
        quant_config: Optional[Inkling2QuantConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        self.quant_config = quant_config
        self.start_layer = 0
        self.end_layer = config.text_config.num_attention_layers
        self.llm = Inkling2CausalLLM(
            config.text_config, quant_config, _add_prefix("llm", prefix)
        )
        self.visual = None
        if config.vision_config is not None:
            from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder

            self.visual = Inkling2VisionEncoder(
                config.vision_config, config.text_config.hidden_size
            )
        self.mm_pattern = MultiModalityDataPaddingPatternMultimodalTokens()

    @property
    def model(self):
        return self.llm

    @property
    def lm_head(self):
        return self.llm.lm_head

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def get_draft_input_embeddings(self):
        return self.llm.get_input_embeddings()

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.llm.layers_to_capture)

    def set_dspark_layers_to_capture(self, layer_ids: list[int]) -> None:
        self.llm.layers_to_capture = sorted(set(int(x) for x in layer_ids))

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        # Include the post-final-norm sentinel (48) used by Inkling2 MTP
        num_visits = self.text_config.num_layer_visits
        full_ids = sorted(set([*(int(x) for x in layer_ids), num_visits]))
        self.llm.layers_to_capture = full_ids

    def commit_verify_sconv(
        self, req_pool_indices: torch.Tensor, commit_lens: torch.Tensor
    ) -> None:
        if self.llm.sconv_pool is not None:
            self.llm.sconv_pool.commit_verify(req_pool_indices, commit_lens)

    def get_attention_sliding_window_size(self) -> int:
        return self.text_config.sliding_window_size

    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
        return self.mm_pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        if self.visual is None:
            raise ValueError("Inkling2 vision_config missing")
        grids = torch.cat(
            [item.model_specific_data["vision_grid_thw"].cpu() for item in items]
        )
        num_patches = int(grids.prod(dim=1).sum())
        group = get_attention_tp_group()
        param = next(self.visual.parameters())
        if group.rank_in_group == 0:
            patches = torch.cat([item.feature for item in items]).to(
                device=param.device, dtype=param.dtype
            )
            output = self.visual(patches, grids).contiguous()
        else:
            output = torch.empty(
                (num_patches, self.text_config.hidden_size),
                device=param.device,
                dtype=param.dtype,
            )
        if group.world_size > 1:
            torch.distributed.broadcast(output, src=group.ranks[0], group=group.device_group)
        return output

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if forward_batch.contains_mm_inputs():
            hidden = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.llm,
                data_embedding_funcs={Modality.IMAGE: self.get_image_feature},
                positions=positions,
            )
        else:
            if input_embeds is not None:
                input_embeds = self.llm.embed_norm(input_embeds)
            hidden = self.llm(input_ids, positions, forward_batch, input_embeds)

        auxiliary = None
        if self.capture_aux_hidden_states:
            hidden, auxiliary = hidden
        return self.llm.logits_processor(
            input_ids,
            hidden,
            self.llm.lm_head,
            forward_batch,
            aux_hidden_states=auxiliary,
        )

    def post_load_weights(self) -> None:
        self.llm.prepare_loop()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        packed_shards: dict[str, set[int]] = {}
        for checkpoint_name, weight in weights:
            name = checkpoint_name.removeprefix("model.")
            if name.startswith(("audio.", "mtp.")):
                continue
            if self.visual is None and name.startswith(("visual.", "vision.")):
                continue
            name = name.replace(".embed.weight", ".embed_tokens.weight")
            name = name.replace(".unembed.weight", ".lm_head.weight")
            name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
            name = name.replace(".embed.embed_norm.", ".embed_norm.")

            shard = None
            for i, projection in enumerate(QKVR_PROJECTION_NAMES):
                if f".attn.{projection}." in name:
                    name = name.replace(f".{projection}.", ".kvqr.")
                    shard = i
                    break
            for suffix in ("scale", "amax", "outer_scale_denominator"):
                name = name.replace(f"_weight_{suffix}", f"_{suffix}")
            if name not in params:
                raise ValueError(f"Unrecognized Inkling2 checkpoint tensor: {checkpoint_name} -> {name}")
            param = params[name]
            if weight.dtype == torch.bfloat16 and param.dtype == torch.float16:
                weight = weight.to(torch.float16)
            elif weight.dtype != param.dtype and param.dtype in (torch.float16, torch.float32):
                weight = weight.to(param.dtype)
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is not None:
                loader(param, weight, shard)
                packed_shards.setdefault(name, set()).add(shard)
            else:
                loader(param, weight)
            loaded.add(name)

        missing = set(params) - loaded
        if missing:
            raise ValueError(f"Missing Inkling2 checkpoint tensors: {sorted(missing)}")
        self.post_load_weights()
        return loaded


class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    """Looped Inkling-2 target architecture (e.g., Inkling-2-Mini)."""


EntryClass = [Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration]
