from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.jit_kernel.sm70_inkling2_ops import (
    dense_fp16,
    mix_rmsnorm,
    quantize_w8_u8,
    rms_norm,
    rnn_step_sm70,
)
from sglang.srt.distributed import get_tensor_model_parallel_world_size, get_tp_group
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import DFlashDraftModel


class Inkling2MTPHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        markov_rank: int,
        hidden_size: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.markov_rank = int(markov_rank)
        self.markov_w1 = nn.Embedding(self.vocab_size, self.markov_rank)
        self.rnn_proj = nn.Linear(
            2 * self.markov_rank + 2 * self.hidden_size, 3 * self.markov_rank
        )
        self.hidden_out = nn.Linear(self.markov_rank, self.hidden_size)
        self.dflare_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self._fold_weight: Optional[torch.Tensor] = None
        self._fold_bias: Optional[torch.Tensor] = None
        self._fold_w8: Optional[torch.Tensor] = None
        self._fold_s8: Optional[torch.Tensor] = None
        self.step_softcap: Optional[float] = None
        self.step_vocab_limit: int = self.vocab_size

    @torch.no_grad()
    def attach_fold(self, lm_head_weight: torch.Tensor) -> None:
        assert lm_head_weight.ndim == 2 and lm_head_weight.shape[1] == self.hidden_size
        self._fold_weight = lm_head_weight.new_empty(
            (lm_head_weight.shape[0], self.markov_rank)
        )
        self._fold_bias = lm_head_weight.new_empty((lm_head_weight.shape[0],))
        projection = self.hidden_out.weight.double()
        bias = self.hidden_out.bias.double()
        for start in range(0, lm_head_weight.shape[0], 4096):
            rows = slice(start, min(start + 4096, lm_head_weight.shape[0]))
            head = lm_head_weight[rows].double()
            folded_w = head @ projection
            folded_b = head @ bias
            self._fold_weight[rows].copy_(folded_w.to(self._fold_weight.dtype))
            self._fold_bias[rows].copy_(folded_b.to(self._fold_bias.dtype))
        if os.environ.get("SGLANG_SM70_INKLING2_W8A16", "1") != "0" and self._fold_weight.dtype == torch.float16:
            self._fold_w8, self._fold_s8 = quantize_w8_u8(self._fold_weight)


class Inkling2ForConditionalGenerationMTP(DFlashDraftModel):
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["mtp.safetensors"]
    safetensors_index_file = None
    supports_pre_gather_target_hidden_projection = False
    supports_fused_context_kv = False
    folds_static_verify_commit = True

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        if quant_config is not None:
            raise ValueError("Inkling2 MTP requires unquantized checkpoint weights")
        if getattr(config, "q_bias", False) or getattr(config, "o_bias", False):
            raise ValueError("Inkling2 MTP does not support attention projection biases")
        DFlashDraftModel.__init__(self, config, quant_config=None, prefix=prefix)
        hidden = int(config.hidden_size)
        eps = float(config.rms_norm_eps)
        raw_bs = int(getattr(config, "block_size", 8))
        gamma_cfg = getattr(config, "dspark_block_size", None)
        if gamma_cfg is not None:
            self.gamma = int(gamma_cfg)
            self.block_size = self.gamma + 1
        else:
            self.block_size = raw_bs
            self.gamma = self.block_size - 1
        self.sample_from_anchor = False
        self.num_stages = int(config.num_hidden_layers)
        target_ids = list(getattr(config, "dspark_target_layer_ids", config.target_layer_ids))
        self.num_context_features = len(target_ids)
        self.fc = None
        self.hidden_norm = None
        self.embed_tokens = None
        self.lm_head = None

        padded_vocab = int(getattr(config, "padded_vocab_size", config.vocab_size))
        unpadded_vocab = int(getattr(config, "unpadded_vocab_size", config.vocab_size))
        self.unpadded_vocab_size = unpadded_vocab
        self.markov_head = Inkling2MTPHead(
            padded_vocab, int(config.markov_rank), hidden, eps
        )
        softcap = getattr(config, "final_logit_softcapping", None)
        self.markov_head.step_softcap = (
            float(softcap) if softcap is not None and float(softcap) > 0 else None
        )
        self.markov_head.step_vocab_limit = unpadded_vocab

        self.fuse_weight = nn.Parameter(
            torch.zeros(self.num_stages + 1, self.num_context_features),
            requires_grad=False,
        )
        self.mask_embed = nn.Parameter(torch.zeros(hidden), requires_grad=False)
        self.register_buffer(
            "_fuse_alpha",
            torch.zeros(self.num_stages + 1, self.num_context_features),
            persistent=True,
        )
        self._f_rnn_rows: Optional[torch.Tensor] = None
        self._f_rnn_buf: Optional[torch.Tensor] = None
        self._rnn_inp_bufs: dict[int, torch.Tensor] = {}

        local_ids = set(getattr(config, "local_layer_ids", []))
        for layer_id, layer in enumerate(self.layers):
            attn = layer.self_attn
            attn.attn.window_anchor_at_start = layer_id in local_ids
            attn.kv_proj_ctx = QKVParallelLinear(
                hidden_size=hidden,
                head_size=attn.head_dim,
                total_num_heads=0,
                total_num_kv_heads=attn.total_num_kv_heads,
                bias=False,
            )
            attn.k_norm_ctx = RMSNorm(attn.head_dim, eps=eps)
            layer.dflare_norm = RMSNorm(hidden, eps=eps)
            if int(get_tensor_model_parallel_world_size()) == 4 and getattr(get_tp_group(), "_sm70_nv2_p2p", False):
                from sglang.srt.models.inkling2 import _inkling2_all_reduce
                for rp in (attn.o_proj, layer.mlp.down_proj):
                    if getattr(rp, "reduce_results", False):
                        rp.reduce_results = False
                        orig_fwd = rp.forward
                        def _make_nv2_fwd(fn):
                            def _nv2_fwd(x):
                                out, bias = fn(x)
                                return _inkling2_all_reduce(out), bias
                            return _nv2_fwd
                        rp.forward = _make_nv2_fwd(orig_fwd)

    def _to_runtime_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        runtime_dtype = self.mask_embed.dtype
        return tensor if tensor.dtype == runtime_dtype else tensor.to(runtime_dtype)

    def set_block_size(self, block_size: int) -> None:
        if int(block_size) != self.block_size:
            raise ValueError(
                f"Inkling2 MTP requires checkpoint block_size={self.block_size}, got {block_size}"
            )

    def attach_shared_modules(self, *, embed_tokens, lm_head) -> None:
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.markov_head.attach_fold(lm_head.weight)

    def ensure_propose_staging(self, req_pool_size: int) -> None:
        if self._f_rnn_buf is None or self._f_rnn_buf.shape[0] != req_pool_size + 1:
            with torch.inference_mode(False):
                self._f_rnn_buf = torch.zeros(
                    (req_pool_size + 1, int(self.config.hidden_size)),
                    dtype=self.mask_embed.dtype,
                    device=self.mask_embed.device,
                )

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        ids = input_ids.view(-1, self.block_size)
        dtype = self.mask_embed.dtype
        hidden = self.mask_embed.expand(ids.shape[0], self.block_size, -1).clone()
        hidden[:, 0, :] = self.embed_tokens(ids[:, 0]).to(dtype)
        return hidden.view(-1, hidden.shape[-1])

    def _mix_norm(self, targets: torch.Tensor, row: int, norm: RMSNorm) -> torch.Tensor:
        alpha = self._fuse_alpha[row].to(targets.dtype)
        return mix_rmsnorm(targets, alpha, norm.weight, norm.variance_epsilon)

    def compute_f_rnn(self, target_hidden_last: torch.Tensor) -> torch.Tensor:
        targets = target_hidden_last.view(
            target_hidden_last.shape[0],
            self.num_context_features,
            int(self.config.hidden_size),
        )
        return self._mix_norm(targets, -1, self.markov_head.dflare_norm)

    def store_f_rnn(
        self, req_pool_indices: torch.Tensor, target_hidden_rows: torch.Tensor
    ) -> None:
        assert self._f_rnn_buf is not None
        bs = int(target_hidden_rows.shape[0])
        if bs == 0:
            return
        features = self.compute_f_rnn(target_hidden_rows)
        self._f_rnn_buf.index_copy_(
            0,
            req_pool_indices.view(-1)[:bs].long(),
            features.to(self._f_rnn_buf.dtype),
        )

    def store_verify_commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        verify_hidden: torch.Tensor,
        commit_lens: torch.Tensor,
        stride: int,
        valid: Optional[torch.Tensor] = None,
    ) -> None:
        bs = int(commit_lens.shape[0])
        if bs == 0:
            return
        indices = req_pool_indices[:bs].view(-1).long()
        if valid is not None:
            indices = torch.where(valid, indices, self._f_rnn_buf.shape[0] - 1)
        rows = torch.arange(bs, device=verify_hidden.device)
        last_hidden = verify_hidden.view(bs, stride, -1)[rows, commit_lens.long() - 1]
        self.store_f_rnn(indices, last_hidden)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        **kwargs,
    ):
        batch_size, remainder = divmod(input_ids.numel(), self.block_size)
        assert remainder == 0, f"input_ids={input_ids.numel()} not divisible by {self.block_size}"
        assert self._f_rnn_buf is not None, "ensure_propose_staging was not called"
        self._f_rnn_rows = self._f_rnn_buf.index_select(
            0, forward_batch.req_pool_indices.view(-1)[:batch_size].long()
        )
        input_embeds = self.forward_embed(input_ids)
        return DFlashDraftModel.forward(
            self,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )

    @torch.no_grad()
    def sample_greedy_block(
        self,
        *,
        hidden_states: torch.Tensor,
        anchor_tokens: torch.Tensor,
        lm_head: nn.Module,
    ) -> torch.Tensor:
        # Semi-AR 7-step greedy proposal using folded hidden_out and 8-byte TP top-1 gather.
        if hidden_states.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states, got {tuple(hidden_states.shape)}")
        if hidden_states.shape[1] == self.block_size:
            pred_hidden = hidden_states[:, 1:, :].contiguous()
        elif hidden_states.shape[1] == self.gamma:
            pred_hidden = hidden_states.contiguous()
        else:
            raise ValueError(
                f"Expected width {self.block_size} or {self.gamma}, got {tuple(hidden_states.shape)}"
            )

        bs = int(pred_hidden.shape[0])
        assert self.markov_head._fold_weight is not None and self.markov_head._fold_bias is not None
        assert self._f_rnn_rows is not None and self._f_rnn_rows.shape[0] >= bs

        weight = lm_head.weight
        shard = getattr(lm_head, "shard_indices", None)
        tp_size = int(get_tensor_model_parallel_world_size())
        if shard is not None:
            start_idx = int(shard.org_vocab_start_index)
            valid_rows = max(
                0,
                min(int(shard.num_org_elements), self.unpadded_vocab_size - start_idx),
            )
        else:
            start_idx = 0
            valid_rows = min(int(weight.shape[0]), self.unpadded_vocab_size)

        flat_h = pred_hidden.reshape(-1, pred_hidden.shape[-1]).to(weight.dtype)
        if valid_rows > 0:
            w8 = getattr(lm_head, "_w8_u8", None)
            s8 = getattr(lm_head, "_w8_s8", None)
            if 0 < flat_h.shape[0] <= 16 and flat_h.dtype == torch.float16 and w8 is not None and s8 is not None and w8.numel() > 0:
                local_base = dense_fp16(flat_h, w8[:valid_rows], w_scale=s8[:valid_rows]).view(
                    bs, self.gamma, valid_rows
                )
            elif 0 < flat_h.shape[0] <= 16 and flat_h.dtype == torch.float16 and weight.dtype == torch.float16:
                local_base = dense_fp16(flat_h, weight[:valid_rows]).view(
                    bs, self.gamma, valid_rows
                )
            else:
                local_base = torch.matmul(flat_h, weight[:valid_rows].T).view(
                    bs, self.gamma, valid_rows
                )
            fold_w = self.markov_head._fold_weight[:valid_rows]
            fold_b = self.markov_head._fold_bias[:valid_rows]
            fold_w8 = self.markov_head._fold_w8[:valid_rows] if self.markov_head._fold_w8 is not None else None
            fold_s8 = self.markov_head._fold_s8[:valid_rows] if self.markov_head._fold_s8 is not None else None
        else:
            local_base = None
            fold_w = None
            fold_b = None
            fold_w8 = None
            fold_s8 = None

        state = pred_hidden.new_zeros((bs, self.markov_head.markov_rank))
        f_rnn = self._f_rnn_rows[:bs].to(pred_hidden.dtype)
        width = 2 * self.markov_head.markov_rank + 2 * self.markov_head.hidden_size
        inp_buf = self._rnn_inp_bufs.get(bs)
        if inp_buf is None or inp_buf.device != pred_hidden.device or inp_buf.dtype != pred_hidden.dtype:
            inp_buf = pred_hidden.new_empty((bs, width))
            if not torch.cuda.is_current_stream_capturing():
                self._rnn_inp_bufs[bs] = inp_buf

        proposed = []
        previous = anchor_tokens.view(-1)[:bs].long()
        tp_group = get_tp_group() if tp_size > 1 else None

        for step in range(self.gamma):
            state, latent = rnn_step_sm70(
                state,
                previous,
                self.markov_head.markov_w1.weight,
                pred_hidden[:, step, :],
                f_rnn,
                self.markov_head.rnn_proj,
                inp_buf=inp_buf,
            )
            if valid_rows > 0:
                if 0 < bs <= 16 and latent.dtype == torch.float16 and fold_w8 is not None and fold_s8 is not None:
                    fold_proj = dense_fp16(latent, fold_w8, fold_b, w_scale=fold_s8)
                else:
                    fold_proj = F.linear(latent, fold_w, fold_b)
                step_logits = local_base[:, step, :] + fold_proj
                local_vals, local_ids = torch.max(step_logits, dim=-1)
                global_ids = local_ids + start_idx
            else:
                local_vals = torch.full(
                    (bs,), float("-inf"), dtype=torch.float32, device=pred_hidden.device
                )
                global_ids = torch.zeros(
                    (bs,), dtype=torch.int64, device=pred_hidden.device
                )

            from sglang.srt.models.inkling2 import _inkling2_tp_top1_gather
            previous = _inkling2_tp_top1_gather(local_vals, global_ids, tp_size)
            proposed.append(previous)

        return torch.stack(proposed, dim=1)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "Inkling2 MTP requires a separate target mixture per layer via write_target_hidden_kv"
        )

    def write_target_hidden_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        pool,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        target_hidden_is_projected: bool = False,
        swa_loc: Optional[torch.Tensor] = None,
    ) -> None:
        if target_hidden.numel() == 0:
            return
        targets = target_hidden.view(
            target_hidden.shape[0],
            self.num_context_features,
            int(self.config.hidden_size),
        )
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            context = self._mix_norm(targets, i, layer.dflare_norm)
            kv, _ = attn.kv_proj_ctx(context.to(attn.kv_proj_ctx.weight.dtype))
            k, v = kv.split([attn.kv_size, attn.kv_size], dim=-1)
            k = attn.k_norm_ctx(k.reshape(-1, attn.head_dim)).view_as(k)
            k = attn.apply_k_rope(positions, k)
            k = k.view(-1, attn.num_kv_heads, attn.head_dim)
            v = v.view(-1, attn.num_kv_heads, attn.head_dim)
            k_scale = attn.attn.k_scale if attn.attn.k_scale is not None else 1.0
            v_scale = attn.attn.v_scale if attn.attn.v_scale is not None else 1.0
            if cache_loc_2d is not None and commit_lens is not None:
                pool.set_kv_buffer_prefix_valid(
                    attn.attn,
                    cache_loc_2d,
                    commit_lens,
                    k,
                    v,
                    k_scale,
                    v_scale,
                )
            else:
                pool.set_kv_buffer(
                    attn.attn,
                    cache_loc,
                    k,
                    v,
                    k_scale,
                    v_scale,
                )

    def post_load_weights(self) -> None:
        fuse_alpha = torch.softmax(self.fuse_weight.float(), dim=-1).to(
            self.fuse_weight.dtype
        )
        self._fuse_alpha.copy_(fuse_alpha)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = {
            name: param
            for name, param in self.named_parameters()
            if not name.startswith(("embed_tokens.", "lm_head."))
        }
        mapping = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".k_proj_ctx.", ".kv_proj_ctx.", "k"),
            (".v_proj_ctx.", ".kv_proj_ctx.", "v"),
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        )
        loaded, shards = set(), {}
        for checkpoint_name, weight in weights:
            name = checkpoint_name.removeprefix("model.mtp.")
            shard = None
            for source, destination, shard_id in mapping:
                if source in name:
                    name, shard = name.replace(source, destination), shard_id
                    break
            if name not in params:
                raise ValueError(f"Unrecognized MTP checkpoint tensor: {checkpoint_name}")
            param = params[name]
            if weight.dtype == torch.bfloat16 and param.dtype == torch.float16:
                weight = weight.to(torch.float16)
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, weight)
            else:
                pieces = shards.setdefault(name, set())
                loader(param, weight, shard)
                pieces.add(shard)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise ValueError(f"Missing MTP checkpoint tensors: {sorted(missing)}")
        self.post_load_weights()
        return loaded


EntryClass = Inkling2ForConditionalGenerationMTP
