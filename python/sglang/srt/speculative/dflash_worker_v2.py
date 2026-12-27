import os
import logging
from collections import deque
from typing import Deque, List, Optional, Tuple

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    compute_position,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    compute_dflash_correct_drafts_and_bonus,
    compute_dflash_sampling_correct_drafts_and_bonus,
    compute_dflash_sparse_tp_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
    synchronize_dflash_sampling_results,
)
from sglang.srt.speculative.dflash_worker import DFlashWorker
from sglang.srt.speculative.eagle_info_v2 import assign_extend_cache_locs_func
from sglang.srt.speculative.spec_utils import (
    assign_req_to_token_pool_func,
    generate_token_bitmask,
)
from sglang.srt.speculative.triton_ops.dflash_accept_bonus import (
    _compute_dflash_accept_bonus_triton_unchecked,
)
from sglang.srt.speculative.triton_ops.dflash_prepare_block import (
    _prepare_dflash_draft_block_unchecked,
)
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)


class _DFlash2GraphSampler:
    """Capture-safe DFlash2 candidate scoring and path selection tail."""

    def __init__(self, *, draft_model, block_size: int, max_bs: int, device) -> None:
        self.draft_model = draft_model
        self.selector = draft_model.candidate_selector
        self.block_size = int(block_size)
        self.gamma = self.block_size - 1
        self.top_k = int(self.selector.top_k)
        max_bs = int(max_bs)

        self.out = torch.empty((max_bs, self.gamma), dtype=torch.int64, device=device)
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.uniforms = torch.empty(
            (max_bs, self.gamma), dtype=torch.float32, device=device
        )
        self.candidate_out = torch.empty(
            (max_bs, self.gamma, self.top_k), dtype=torch.int64, device=device
        )
        self.q_out = torch.empty(
            (max_bs, self.gamma, self.top_k), dtype=torch.float32, device=device
        )
        self._all_greedy_staged = True

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        if sampling_info is None or sampling_info.is_all_greedy:
            if not self._all_greedy_staged:
                self.temperatures.fill_(1.0)
                self.greedy_mask.fill_(True)
                self._all_greedy_staged = True
            return
        self._all_greedy_staged = False
        torch.clamp(
            sampling_info.temperatures.view(-1)[:bs].to(torch.float32),
            min=1e-5,
            out=self.temperatures[:bs],
        )
        self.greedy_mask[:bs].copy_(sampling_info.top_ks.view(-1)[:bs] <= 1)
        # Synchronize selector uniforms across TP ranks before draft CUDA graph replay
        # so every TP rank proposes and verifies the exact same token chain.
        u = self.uniforms[:bs]
        u.uniform_()
        tp_group = get_tp_group()
        world_size = int(tp_group.world_size)
        if world_size > 1:
            broadcast_done = False
            if world_size == 4 and u.is_cuda:
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2

                if _nv2.can_broadcast_rank0(u):
                    _nv2.broadcast_rank0_inplace(u)
                    broadcast_done = True
            if not broadcast_done:
                tp_group.broadcast(u, src=0)

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> None:
        bs = int(hidden_states.shape[0]) // self.block_size
        block_ids = input_ids.view(bs, self.block_size)
        pred_hidden = hidden_states.view(bs, self.block_size, -1)[:, 1:, :]
        candidate_ids, unary_logits = self.draft_model.compute_candidates(
            pred_hidden.reshape(-1, pred_hidden.shape[-1])
        )
        candidate_ids = candidate_ids.view(bs, self.gamma, self.top_k)
        scores = self.selector.build_lattice(
            candidate_ids=candidate_ids,
            unary_logits=unary_logits.view(bs, self.gamma, self.top_k),
            hidden_states=pred_hidden,
            anchor_token_ids=block_ids[:, 0],
        )
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.uniforms[:bs],
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        self.out[:bs].copy_(tokens)
        self.candidate_out[:bs].copy_(candidate_ids)
        self.q_out[:bs].copy_(q_rows)


class DFlashWorkerV2(DFlashWorker):
    """DFLASH speculative decoding worker (spec-v2 overlap scheduling).

    This is intentionally implemented as a *separate* worker from the existing
    spec-v1 `DFlashWorker` (non-overlap), to keep the v1 path stable and to
    minimize risk while bringing up overlap scheduling.
    """

    def _draft_kv_cache_dtype(self, server_args: ServerArgs) -> str:
        # On Volta (SM70), fp8_e5m2 is natively supported end-to-end by
        # sm70_fp8_e5m2_cache_write and sm70_dflash_sliding_verify (zero-LUT
        # __byte_perm unpack), keeping draft KV aligned with pool_configurator's
        # FP8 token budget. Keep FP16 fallback only for non-E5M2 FP8 (e.g. E4M3).
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] == 7
            and server_args.kv_cache_dtype != "fp8_e5m2"
        ):
            return "auto"
        return super()._draft_kv_cache_dtype(server_args)

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            attn_cp_rank=attn_cp_rank,
            moe_dp_rank=moe_dp_rank,
            nccl_port=nccl_port,
            target_worker=target_worker,
        )
        supports_gpu_triton = is_cuda() or is_hip()
        self._use_triton_prepare_block = supports_gpu_triton
        self._use_triton_accept_bonus = supports_gpu_triton
        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._selector_graph_sampler: Optional[_DFlash2GraphSampler] = None
        self._selector_graph_samplers: dict[int, _DFlash2GraphSampler] = {}
        self._active_capture_sampler: Optional[_DFlash2GraphSampler] = None
        self._tier_block_bufs: dict[int, tuple] = {}
        self._tier_spec_infos: dict[int, DFlashVerifyInput] = {}
        self.max_spec_bs: int = int(os.environ.get("SGLANG_DFLASH_MAX_BS", "0"))
        self._tiered_blocks: bool = (
            os.environ.get("SGLANG_DFLASH_TIERED", "0") == "1"
            and int(self.block_size) == 16
            and self.max_spec_bs >= 8
        )
        self._adaptive_c1_enabled: bool = (
            self._tiered_blocks
            and os.environ.get("SGLANG_DFLASH_ADAPTIVE_C1", "0") == "1"
        )
        self._bypass_stochastic_bs: int = int(
            os.environ.get("SGLANG_DFLASH_BYPASS_STOCHASTIC_BS", "0")
        )
        self._c1_eff_block: int = 8
        self._c1_ema: float = 4.0
        self._c1_steps_in_block: int = 0
        self._c1_last_bs: int = 0
        self._c1_pending_steps: Deque[Tuple[int, int]] = deque(maxlen=8)
        self._bypass_ones_buf: Optional[torch.Tensor] = None

        if (
            self._draft_cuda_graph_deferred
            and server_args.speculative_algorithm == "DFLASH"
        ):
            if self.selector is not None:
                target_model = self.target_worker.model_runner.model
                lm_head = getattr(target_model, "lm_head", None)
                if lm_head is None or not hasattr(lm_head, "weight"):
                    raise RuntimeError(
                        "DFlash2 requires the target model to expose `lm_head` with `weight`."
                    )
                self.draft_model.lm_head = lm_head
                if hasattr(self.draft_model, "maybe_init_sm70_w8_lm_head"):
                    self.draft_model.maybe_init_sm70_w8_lm_head()

                def _capture_selector(_runner, out, forward_batch, _num_tokens):
                    hidden_states = getattr(out, "hidden_states", None)
                    if hidden_states is None:
                        raise RuntimeError(
                            "DFlash2 graph selector requires draft hidden states."
                        )
                    _samp = self._active_capture_sampler or self._selector_graph_sampler
                    assert _samp is not None
                    _samp(hidden_states, forward_batch.input_ids)

                self.draft_model_runner.capture_tail_hooks.append(_capture_selector)

            self.draft_model_runner.server_args.disable_cuda_graph = False
            self.draft_worker.server_args.disable_cuda_graph = False
            if self._tiered_blocks:
                from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

                _cg_bs = server_args.cuda_graph_bs
                _cg_max = max(_cg_bs) if _cg_bs else self.max_spec_bs
                _bs_cap = min(self.max_spec_bs, _cg_max)
                _t3 = [b for b in (10, 12, 14, 16) if b <= _bs_cap]
                _t4_base = (1, 2, 3, 4, 5, 6, 8) if self._adaptive_c1_enabled else (5, 6, 8)
                _t8_base = (1, 2, 3, 4) if self._adaptive_c1_enabled else (3, 4)
                _t4 = [b for b in _t4_base if b <= _bs_cap]
                _t8 = [b for b in _t8_base if b <= _bs_cap]
                _t16 = [b for b in (1, 2) if b <= _bs_cap] or [1]
                tiers = []
                if _t3:
                    tiers.append((3, _t3))
                if _t4:
                    tiers.append((4, _t4))
                if _t8:
                    tiers.append((8, _t8))
                tiers.append((16, _t16))
                self.draft_model_runner.verify_graph_runners = {}
                for ti, (blk, bs_list) in enumerate(tiers):
                    if hasattr(self.draft_model, "set_block_size"):
                        self.draft_model.set_block_size(blk)
                    if self.selector is not None:
                        _samp = _DFlash2GraphSampler(
                            draft_model=self.draft_model,
                            block_size=blk,
                            max_bs=max(bs_list),
                            device=self.device,
                        )
                        self._selector_graph_samplers[blk] = _samp
                        self._active_capture_sampler = _samp
                        if blk == int(self.block_size):
                            self._selector_graph_sampler = _samp
                    runner = CudaGraphRunner(
                        self.draft_model_runner,
                        speculative_num_draft_tokens=blk,
                        capture_bs_override=bs_list,
                        skip_init_attn_cuda_graph_state=(ti > 0),
                        attn_max_bs_override=self.max_spec_bs,
                        attn_max_num_token_override=64,
                    )
                    self.draft_model_runner.verify_graph_runners[blk] = runner
                    if blk == int(self.block_size):
                        self.draft_model_runner.graph_runner = runner
                if hasattr(self.draft_model, "set_block_size"):
                    self.draft_model.set_block_size(int(self.block_size))
                self._active_capture_sampler = None
                if self.tp_rank == 0:
                    logger.info(
                        "DFlash2 tiered CUDA graphs captured: %s (selector folded).",
                        [(b, l) for b, l in tiers],
                    )
            else:
                if self.selector is not None:
                    graph_bs = server_args.cuda_graph_bs or [
                        server_args.cuda_graph_max_bs or 1
                    ]
                    _sel_max_bs = max(int(value) for value in graph_bs)
                    if self.max_spec_bs > 0:
                        _sel_max_bs = min(_sel_max_bs, self.max_spec_bs)
                    self._selector_graph_sampler = _DFlash2GraphSampler(
                        draft_model=self.draft_model,
                        block_size=self.block_size,
                        max_bs=_sel_max_bs,
                        device=self.device,
                    )
                    self._active_capture_sampler = self._selector_graph_sampler
                self.draft_model_runner.init_device_graphs()
                self._active_capture_sampler = None
                if self.tp_rank == 0:
                    message = (
                        "DFlash2 selector folded into the draft CUDA graph."
                        if self._selector_graph_sampler is not None
                        else "DFLASH draft CUDA graph initialized after worker setup."
                    )
                    logger.info(message)

    @property
    def spec_v2_attn_backends(self) -> tuple:
        """All attention backends touched by a DFlash v2 iteration."""
        return (
            self.target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def _ensure_accept_bonus_buffers(self, bs: int) -> None:
        if self._accept_bonus_buffer_cap >= int(bs):
            return

        new_cap = max(
            int(bs),
            (
                self._accept_bonus_buffer_cap * 2
                if self._accept_bonus_buffer_cap > 0
                else int(bs)
            ),
        )
        device = self.device
        block_size = int(self.block_size)
        self._accept_len_buf = torch.empty((new_cap,), dtype=torch.int32, device=device)
        self._commit_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        self._bonus_id_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        self._out_tokens_bufs = [
            torch.empty((new_cap, block_size), dtype=torch.int64, device=device)
            for _ in range(2)
        ]
        self._new_seq_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._accept_bonus_buffer_cap = new_cap

    def _next_accept_bonus_buffers(
        self, bs: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        self._ensure_accept_bonus_buffers(bs)
        assert self._accept_len_buf is not None
        slot = self._accept_bonus_buffer_slot
        self._accept_bonus_buffer_slot = (slot + 1) % 2
        return (
            self._accept_len_buf[:bs],
            self._commit_lens_bufs[slot][:bs],
            self._bonus_id_bufs[slot][:bs],
            self._out_tokens_bufs[slot][:bs],
            self._new_seq_lens_bufs[slot][:bs],
        )

    def _validate_phase1_sampling_support(self, batch: ScheduleBatch) -> None:
        sampling_info = batch.sampling_info
        if sampling_info is None or sampling_info.is_all_greedy:
            return

        if self.selector is not None and not is_dflash_sampling_verify_available():
            raise RuntimeError(
                "DFlash2 non-greedy decoding requires the speculative sampling kernel."
            )

        if (
            not is_dflash_sampling_verify_available()
            and not self._warned_sampling_fallback
            and self.tp_rank == 0
        ):
            logger.warning(
                "DFLASH non-greedy verification is unavailable on this build/device; "
                "falling back to greedy argmax verification."
            )
            self._warned_sampling_fallback = True

    def _reset_adaptive_c1(self) -> None:
        self._c1_eff_block = 8
        self._c1_ema = 4.0
        self._c1_steps_in_block = 0

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        if not self._adaptive_c1_enabled or not num_correct_drafts_per_req:
            return
        if not self._c1_pending_steps:
            return
        step_bs, step_blk = self._c1_pending_steps.popleft()
        if step_bs <= 0 or step_bs > 4 or step_blk <= 1:
            return
        avg_commit = 1.0 + (sum(num_correct_drafts_per_req) / len(num_correct_drafts_per_req))
        obs = avg_commit
        if step_blk == 4 and avg_commit >= 3.5:
            obs = max(obs, 5.2)
        elif step_blk == 8 and avg_commit >= 6.5:
            obs = max(obs, 8.5)
        self._c1_ema = 0.65 * self._c1_ema + 0.35 * obs
        self._c1_steps_in_block += 1
        cur = self._c1_eff_block
        if cur == 16:
            if self._c1_steps_in_block >= 3 and self._c1_ema < 4.4:
                self._c1_eff_block = 8
                self._c1_steps_in_block = 0
        elif cur == 8:
            if self._c1_steps_in_block >= 2 and self._c1_ema >= 5.1:
                self._c1_eff_block = 16
                self._c1_steps_in_block = 0
            elif self._c1_steps_in_block >= 4 and self._c1_ema < 2.25:
                self._c1_eff_block = 4
                self._c1_steps_in_block = 0
        elif cur == 4:
            if self._c1_steps_in_block >= 2 and self._c1_ema >= 2.75:
                self._c1_eff_block = 8
                self._c1_steps_in_block = 0

    def _select_eff_block(self, bs: int) -> int:
        if not self._tiered_blocks:
            return int(self.block_size)
        if bs <= 2:
            if self._adaptive_c1_enabled:
                if self._c1_last_bs > 2:
                    self._reset_adaptive_c1()
                self._c1_last_bs = bs
                return self._c1_eff_block
            return 16
        if bs <= 4:
            if self._adaptive_c1_enabled:
                self._c1_last_bs = bs
                return 4 if self._c1_eff_block == 4 else 8
            return 8
        self._c1_last_bs = bs
        if bs <= 8:
            return 4
        return 3

    def _get_tier_block_buffers(self, bs: int, eff_block: int):
        entry = self._tier_block_bufs.get(eff_block)
        if entry is None or entry[0].shape[0] < bs:
            cap = max(bs, self.max_spec_bs if self.max_spec_bs > 0 else 16)
            dev = self.device
            entry = (
                torch.empty((cap, eff_block), dtype=torch.int64, device=dev),
                torch.empty((cap, eff_block), dtype=torch.int64, device=dev),
                torch.empty((cap, eff_block), dtype=torch.int64, device=dev),
                torch.empty((cap, eff_block), dtype=torch.int64, device=dev),
                torch.arange(eff_block, dtype=torch.int64, device=dev).unsqueeze(0),
            )
            self._tier_block_bufs[eff_block] = entry
        return (
            entry[0][:bs],
            entry[1][:bs],
            entry[2][:bs],
            entry[3][:bs],
            entry[4],
        )

    def _get_tier_draft_spec_info(self, eff_block: int) -> DFlashVerifyInput:
        info = self._tier_spec_infos.get(eff_block)
        if info is None:
            info = DFlashVerifyInput(
                draft_token=None,
                positions=None,
                draft_token_num=eff_block,
                custom_mask=None,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
            self._tier_spec_infos[eff_block] = info
        return info

    def _populate_draft_tokens(
        self,
        *,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        lm_head,
        draft_tokens: torch.Tensor,
        can_run_graph: bool = False,
        sampling_info=None,
        eff_block: Optional[int] = None,
        active_sampler: Optional[_DFlash2GraphSampler] = None,
    ) -> None:
        """Populate the target verification chain from draft hidden states."""
        _eb = int(eff_block) if eff_block is not None else int(self.block_size)
        if int(draft_hidden.shape[1]) != _eb:
            raise ValueError(
                "DFLASH draft forward width must match its verify width, got "
                f"{draft_hidden.shape[1]} and {_eb}."
            )
        _samp = active_sampler if active_sampler is not None else self._selector_graph_sampler
        if _samp is not None and can_run_graph:
            draft_next = _samp.out[: draft_hidden.shape[0]]
            if sampling_info is not None and not sampling_info.is_all_greedy:
                self._selector_sample = (
                    _samp.candidate_out[: draft_hidden.shape[0]],
                    _samp.q_out[: draft_hidden.shape[0]],
                )
            else:
                self._selector_sample = None
        else:
            draft_next = self._propose_dflash_block(
                draft_hidden=draft_hidden,
                block_ids=block_ids,
                lm_head=lm_head,
                sampling_info=sampling_info,
            )
        draft_tokens[:, 0].copy_(block_ids[:, 0])
        draft_tokens[:, 1:].copy_(draft_next)

    def _make_next_draft_input_prefill(
        self,
        *,
        bonus_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        bs = int(seq_lens.numel())
        device = bonus_tokens.device
        return DFlashDraftInputV2(
            topk_p=torch.empty((bs, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((bs, 0), device=device, dtype=torch.int64),
            bonus_tokens=bonus_tokens.to(dtype=torch.int64),
            new_seq_lens=seq_lens.to(dtype=torch.int64),
            hidden_states=torch.empty((bs, 0), device=device, dtype=torch.float16),
        )

    def _make_next_draft_input_decode(
        self,
        *,
        bonus_tokens: torch.Tensor,
        new_seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        bs = int(new_seq_lens.numel())
        device = bonus_tokens.device
        return DFlashDraftInputV2(
            topk_p=torch.empty((bs, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((bs, 0), device=device, dtype=torch.int64),
            bonus_tokens=bonus_tokens.to(dtype=torch.int64),
            new_seq_lens=new_seq_lens.to(dtype=torch.int64),
            hidden_states=torch.empty((bs, 0), device=device, dtype=torch.float16),
        )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
    ) -> GenerationBatchResult:
        if getattr(batch, "return_logprob", False):
            raise ValueError(
                "DFLASH speculative decoding does not support return_logprob yet."
            )
        self._validate_phase1_sampling_support(batch)

        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if self.max_spec_bs > 0:
                for _req in batch.reqs:
                    _req._dflash_bypass_dirty = False
            # Target prefill: capture DFlash aux hidden states for prompt tokens.
            batch.capture_hidden_mode = CaptureHiddenMode.FULL
            batch_output = self.target_worker.forward_batch_generation(batch)

            logits_output, next_token_ids = (
                batch_output.logits_output,
                batch_output.next_token_ids,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            if logits_output.hidden_states is None:
                raise RuntimeError(
                    "DFLASH requires target aux hidden capture for prefill, but got None. "
                    "Make sure the target model has DFlash layers-to-capture configured."
                )

            if batch.extend_lens is None or batch.prefix_lens is None:
                raise RuntimeError(
                    "DFLASH expected extend_lens / prefix_lens to be populated in extend mode, "
                    "but got None."
                )

            # Materialize prompt tokens into the draft KV cache immediately. This is required
            # for radix cache safety (the scheduler may update radix after prefill returns).
            device = next_token_ids.device
            ctx_lens = torch.tensor(
                batch.extend_lens, dtype=torch.int32, pin_memory=True
            ).to(device, non_blocking=True)
            draft_seq_lens = torch.tensor(
                batch.prefix_lens, dtype=torch.int32, pin_memory=True
            ).to(device, non_blocking=True)

            if batch.out_cache_loc is None:
                raise RuntimeError(
                    "DFLASH prefill expected out_cache_loc, but got None."
                )
            positions, _ = compute_position(
                self.model_runner.server_args.attention_backend,
                draft_seq_lens,
                ctx_lens,
                int(sum(batch.extend_lens)),
            )
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=logits_output.hidden_states,
                cache_loc=batch.out_cache_loc,
                positions=positions,
            )
            if hasattr(self.draft_model, "store_f_rnn"):
                last_row_ids = torch.cumsum(ctx_lens.to(torch.int64), dim=0) - 1
                last_rows = logits_output.hidden_states.index_select(0, last_row_ids)
                self.draft_model.store_f_rnn(batch.req_pool_indices, last_rows)

            # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
            logits_output.hidden_states = None

            if self._adaptive_c1_enabled:
                self._reset_adaptive_c1()
            batch_output.next_draft_input = self._make_next_draft_input_prefill(
                bonus_tokens=next_token_ids,
                seq_lens=batch.seq_lens,
            )
            return batch_output

        # Decode / target-verify stage.
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)

        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        if batch.forward_mode.is_idle():
            empty_ids = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_lens = torch.empty((0,), dtype=torch.int32, device=self.device)
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
                new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
            )
            if on_publish is not None:
                on_publish(next_draft_input.new_seq_lens)
            return GenerationBatchResult(
                logits_output=None,
                next_token_ids=empty_ids,
                accept_lens=empty_lens,
                next_draft_input=next_draft_input,
                can_run_cuda_graph=False,
                speculative_num_draft_tokens=int(self.block_size),
                new_seq_lens=next_draft_input.new_seq_lens,
            )

        # `seq_lens` is carried over from the previous overlap iteration and may have been
        # produced on another stream.
        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )

        bs = len(batch.seq_lens)
        device = self.device

        # Adaptive high-concurrency bypass: on dense models where M = bs * block_size
        # crosses the GPU compute wall (e.g. C >= 8 on V100), bypass DFlash draft+verify
        # and run a 1-token target-only ForwardMode.DECODE CUDA graph step instead.
        _non_greedy_high_bs = (
            self._tiered_blocks
            and self._bypass_stochastic_bs > 0
            and bs >= self._bypass_stochastic_bs
            and batch.sampling_info is not None
            and not batch.sampling_info.is_all_greedy
        )
        if self.max_spec_bs > 0 and (
            bs > self.max_spec_bs
            or _non_greedy_high_bs
            or any(getattr(_r, "_dflash_bypass_dirty", False) for _r in batch.reqs)
        ):
            for _r in batch.reqs:
                _r._dflash_bypass_dirty = True
            block_size = int(self.block_size)
            prefix_lens = batch.seq_lens
            new_seq_lens = prefix_lens + 1
            out_cache_loc = self.model_runner.req_to_token_pool.req_to_token[
                batch.req_pool_indices, prefix_lens.to(torch.int64)
            ].to(torch.int64)
            if batch.seq_lens_cpu is not None:
                decode_seq_lens_cpu = batch.seq_lens_cpu + 1
                decode_seq_lens_sum = int(decode_seq_lens_cpu.sum())
            elif draft_input.reserved_seq_lens_cpu is not None:
                decode_seq_lens_cpu = draft_input.reserved_seq_lens_cpu
                decode_seq_lens_sum = int(draft_input.reserved_seq_lens_sum)
            else:
                decode_seq_lens_cpu = None
                decode_seq_lens_sum = int(new_seq_lens.sum().item())

            if batch.has_grammar and batch.sampling_info is not None:
                batch.sampling_info.update_regex_vocab_mask()
            decode_forward_batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=bs,
                input_ids=draft_input.bonus_tokens.view(-1),
                req_pool_indices=batch.req_pool_indices,
                seq_lens=new_seq_lens,
                out_cache_loc=out_cache_loc,
                seq_lens_sum=decode_seq_lens_sum,
                seq_lens_cpu=decode_seq_lens_cpu,
                positions=prefix_lens.to(torch.int64),
                spec_algorithm=self.model_runner.spec_algorithm,
                spec_info=None,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                sampling_info=batch.sampling_info,
            )
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=decode_forward_batch,
                is_verify=False,
                skip_attn_backend_init=False,
            )
            next_token_id = target_out.next_token_ids.view(-1)
            logits_output = target_out.logits_output
            can_run_cuda_graph = target_out.can_run_cuda_graph

            if self._adaptive_c1_enabled:
                self._c1_pending_steps.append((bs, 1))
            if on_publish is not None:
                on_publish(new_seq_lens)

            if self._bypass_ones_buf is None or self._bypass_ones_buf.shape[0] < bs:
                cap = max(bs, 64)
                self._bypass_ones_buf = torch.ones((cap,), dtype=torch.int32, device=device)
            commit_lens = self._bypass_ones_buf[:bs]
            # Fresh per-step tensor for overlap copy_stream safety (matches normal verify path).
            out_tokens = torch.zeros((bs, block_size), dtype=torch.int64, device=device)
            out_tokens[:, 0].copy_(next_token_id)

            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=next_token_id,
                new_seq_lens=new_seq_lens,
            )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=out_tokens.reshape(-1),
                accept_lens=commit_lens,
                can_run_cuda_graph=can_run_cuda_graph,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=block_size,
                new_seq_lens=new_seq_lens,
            )

        # --- 1) Draft a fixed block with the draft model.
        target_model = self.target_worker.model_runner.model
        embed_module = target_model.get_input_embeddings()
        lm_head = getattr(target_model, "lm_head", None)
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise RuntimeError(
                "DFLASH requires the target model to expose `lm_head` with `weight`."
            )

        eff_block = self._select_eff_block(bs)
        if self._adaptive_c1_enabled:
            self._c1_pending_steps.append((bs, eff_block))
        block_size = eff_block
        draft_forward_size = (
            eff_block if self._tiered_blocks else int(getattr(self, "draft_forward_size", block_size))
        )
        self._ensure_draft_block_buffers(bs)
        assert self._draft_seq_lens_cpu_buf is not None

        prefix_lens = batch.seq_lens
        if eff_block != int(self.block_size):
            block_ids, positions_2d, draft_tokens_tier, verify_out_cache_loc_2d, _pos_off = (
                self._get_tier_block_buffers(bs, eff_block)
            )
        else:
            assert self._draft_block_ids_buf is not None
            assert self._draft_block_positions_buf is not None
            assert self._draft_block_tokens_buf is not None
            assert self._draft_verify_out_cache_loc_buf is not None
            block_ids = self._draft_block_ids_buf[:bs]
            positions_2d = self._draft_block_positions_buf[:bs]
            draft_tokens_tier = self._draft_block_tokens_buf[:bs]
            verify_out_cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]
            _pos_off = self._block_pos_offsets
        if self._use_triton_prepare_block:
            try:
                _prepare_dflash_draft_block_unchecked(
                    bonus_tokens=draft_input.bonus_tokens.view(-1),
                    prefix_lens=prefix_lens.view(-1),
                    req_pool_indices=batch.req_pool_indices.view(-1),
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    block_ids_out=block_ids,
                    positions_out=positions_2d,
                    cache_loc_out=verify_out_cache_loc_2d,
                    mask_token_id=int(self._mask_token_id),
                )
            except Exception as e:
                self._use_triton_prepare_block = False
                logger.warning(
                    "DFLASH Triton prepare_block failed; falling back to eager path: %s",
                    e,
                )
                block_ids.fill_(int(self._mask_token_id))
                block_ids[:, 0].copy_(draft_input.bonus_tokens)
                torch.add(
                    prefix_lens.unsqueeze(1),
                    _pos_off,
                    out=positions_2d,
                )
                end_offset = prefix_lens + block_size
                verify_out_cache_loc = assign_extend_cache_locs_func(
                    req_pool_indices=batch.req_pool_indices,
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    start_offset=prefix_lens,
                    end_offset=end_offset,
                    batch_size=bs,
                    draft_token_num=block_size,
                    device=device,
                )
                verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))
        else:
            block_ids.fill_(int(self._mask_token_id))
            block_ids[:, 0].copy_(draft_input.bonus_tokens)
            torch.add(
                prefix_lens.unsqueeze(1),
                self._block_pos_offsets,
                out=positions_2d,
            )
            end_offset = prefix_lens + block_size
            verify_out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens,
                end_offset=end_offset,
                batch_size=bs,
                draft_token_num=block_size,
                device=device,
            )
            verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))

        if hasattr(self.draft_model, "forward_embed"):
            input_embeds = None
        else:
            noise_embedding = embed_module(block_ids[:, :draft_forward_size])
            input_embeds = noise_embedding.view(-1, noise_embedding.shape[-1])

        positions = positions_2d.reshape(-1)
        draft_positions = positions_2d[:, :draft_forward_size].reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
        draft_out_cache_loc = verify_out_cache_loc_2d[:, :draft_forward_size].reshape(
            -1
        )

        seq_lens_cpu = self._draft_seq_lens_cpu_buf[:bs]
        if self.use_compact_draft_cache:
            # Rebuild the draft-local sliding-window view from committed target state.
            draft_prefix_lens = self._compute_compact_draft_seq_lens(prefix_lens)
            seq_lens_cpu.copy_(draft_prefix_lens.to(device="cpu", dtype=torch.int32))

            suffix_start = prefix_lens.to(torch.int64) - draft_prefix_lens.to(
                torch.int64
            )
            suffix_cache_loc = self._gather_req_to_token_segments(
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                req_pool_indices=batch.req_pool_indices,
                start=suffix_start,
                lengths=draft_prefix_lens,
            )
            assign_req_to_token_pool_func(
                batch.req_pool_indices,
                self.draft_model_runner.req_to_token_pool.req_to_token,
                torch.zeros_like(draft_prefix_lens),
                draft_prefix_lens,
                suffix_cache_loc,
                bs,
            )

            block_end = self._draft_block_end_buf[:bs]
            torch.add(draft_prefix_lens, draft_forward_size, out=block_end)
            assign_req_to_token_pool_func(
                batch.req_pool_indices,
                self.draft_model_runner.req_to_token_pool.req_to_token,
                draft_prefix_lens,
                block_end,
                draft_out_cache_loc,
                bs,
            )
            draft_seq_lens = draft_prefix_lens
            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())
        else:
            # Non-windowed path uses the shared overallocated mapping directly.
            # Backend planning only needs a safe upper bound for the committed
            # prefix lengths, not the full allocator reservation length.
            draft_seq_lens = prefix_lens
            if batch.seq_lens_cpu is not None:
                # Host bound = committed prefix + one verify block.
                seq_lens_cpu.copy_(batch.seq_lens_cpu)
                seq_lens_cpu.add_(draft_forward_size)
                draft_seq_lens_sum = int(seq_lens_cpu.sum())
            elif draft_input.reserved_seq_lens_cpu is not None:
                # GPU-only backend: reserved is a safe over-estimate.
                seq_lens_cpu.copy_(draft_input.reserved_seq_lens_cpu)
                draft_seq_lens_sum = int(draft_input.reserved_seq_lens_sum)
            else:
                seq_lens_cpu.copy_(prefix_lens.to("cpu", dtype=torch.int32))
                draft_seq_lens_sum = int(prefix_lens.sum().item())

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=block_ids[:, :draft_forward_size].reshape(-1),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=draft_seq_lens,
            out_cache_loc=draft_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=draft_positions,
            input_embeds=input_embeds,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=(
                self._get_tier_draft_spec_info(eff_block)
                if eff_block != int(self.block_size)
                else self._draft_block_spec_info
            ),
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )

        if self._tiered_blocks and hasattr(self.draft_model, "set_block_size"):
            self.draft_model.set_block_size(eff_block)
        _active_sampler = (
            self._selector_graph_samplers.get(eff_block)
            if self._tiered_blocks
            else self._selector_graph_sampler
        )
        if _active_sampler is not None:
            _active_sampler.stage_sampling_params(
                bs=bs, sampling_info=batch.sampling_info
            )

        with torch.inference_mode():
            draft_out = self.draft_model_runner.forward(forward_batch)
        draft_logits_output = draft_out.logits_output

        draft_hidden = draft_logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError("DFLASH draft model returned no hidden states.")
        draft_hidden = draft_hidden.view(bs, draft_forward_size, -1)

        draft_tokens = draft_tokens_tier
        self._populate_draft_tokens(
            draft_hidden=draft_hidden,
            block_ids=block_ids,
            lm_head=lm_head,
            draft_tokens=draft_tokens,
            can_run_graph=draft_out.can_run_graph,
            sampling_info=batch.sampling_info,
            eff_block=eff_block,
            active_sampler=_active_sampler,
        )

        # --- 2) Target verify.
        # TARGET_VERIFY uses standard causal masking; custom masks are unnecessary here.
        custom_mask = None

        verify_input_ids = draft_tokens.reshape(-1)
        verify_input = DFlashVerifyInput(
            draft_token=verify_input_ids,
            positions=positions,
            draft_token_num=eff_block,
            custom_mask=custom_mask,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )

        batch.out_cache_loc = verify_out_cache_loc
        sampling_info = batch.sampling_info

        need_mamba_verify_commit = hasattr(
            self.target_worker.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )
        seq_lens_pre_verify = prefix_lens if need_mamba_verify_commit else None
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if seq_lens_cpu_backup is not None:
            # Verify host bound = committed prefix + one verify block (matches draft).
            verify_host_seq_lens = seq_lens_cpu_backup + block_size
            batch.seq_lens_cpu = verify_host_seq_lens
            batch.seq_lens_sum = int(verify_host_seq_lens.sum())
        elif draft_input.reserved_seq_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.reserved_seq_lens_cpu
            batch.seq_lens_sum = int(draft_input.reserved_seq_lens_sum)

        verify_forward_batch, _ = verify_input.prepare_for_v2_verify(
            batch, self.target_worker
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup

        # Tier A: when all requests have 1 <= top_k <= 128 and no full-vocab logit
        # adjustments are active, defer full-vocab AllGather in CUDA graph replay and
        # run distributed sparse top-k + sparse speculative sampling directly.
        lm_shard = getattr(lm_head, "shard_indices", None)
        penalizer = (
            getattr(sampling_info, "penalizer_orchestrator", None)
            if sampling_info is not None
            else None
        )
        # Prepare grammar data on CPU if needed (mirrors EAGLE v2). DFLASH verify
        # is a linear chain of length eff_block (supports both fixed and tiered blocks).
        retrieve_next_token_cpu = None
        retrieve_next_sibling_cpu = None
        draft_tokens_cpu = None
        if batch.has_grammar:
            retrieve_next_token_cpu = torch.full(
                (bs, eff_block), -1, dtype=torch.int64
            )
            if eff_block > 1:
                retrieve_next_token_cpu[:, :-1] = torch.arange(
                    1, eff_block, dtype=torch.int64
                )
            retrieve_next_sibling_cpu = torch.full(
                (bs, eff_block), -1, dtype=torch.int64
            )
            draft_tokens_cpu = draft_tokens.cpu()

        can_use_sparse_tp_verify = (
            not batch.has_grammar
            and sampling_info is not None
            and not sampling_info.is_all_greedy
            and is_dflash_sampling_verify_available()
            and self._selector_sample is not None
            and int(self._selector_sample[0].shape[-1]) <= 64
            and bool(getattr(sampling_info, "need_top_k_sampling", False))
            and 1 <= int(draft_input.max_top_k) <= 128
            and (
                draft_input.uniform_top_k_value is None
                or int(draft_input.uniform_top_k_value) > 0
            )
            and lm_shard is not None
            and int(lm_shard.num_org_elements) >= int(draft_input.max_top_k)
            and not getattr(sampling_info, "has_custom_logit_processor", False)
            and getattr(sampling_info, "acc_additive_penalties", None) is None
            and getattr(sampling_info, "acc_scaling_penalties", None) is None
            and (penalizer is None or not penalizer.is_required)
            and getattr(sampling_info, "vocab_mask", None) is None
            and getattr(sampling_info, "logit_bias", None) is None
        )
        if can_use_sparse_tp_verify:
            verify_forward_batch.defer_full_logits_for_sparse_topk = True

        target_out = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
            skip_attn_backend_init=True,
        )
        logits_output = target_out.logits_output
        can_run_cuda_graph = target_out.can_run_cuda_graph

        # Generate vocab mask for grammar-constrained decoding
        vocab_mask = None
        if batch.has_grammar and logits_output.next_token_logits is not None:
            vocab_mask = generate_token_bitmask(
                batch.reqs,
                verify_input,
                retrieve_next_token_cpu,
                retrieve_next_sibling_cpu,
                draft_tokens_cpu,
                batch.sampling_info.vocab_size,
            )
            if vocab_mask is not None:
                assert verify_input.grammar is not None
                vocab_mask = vocab_mask.to(
                    device=logits_output.next_token_logits.device
                )
                # Clear stale extend-stage vocab_mask so it is not re-applied.
                batch.sampling_info.vocab_mask = None

        if sampling_info is not None and logits_output.next_token_logits is not None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=eff_block,
            )

        # Constrain every chain position before accept/bonus sampling picks from it.
        if vocab_mask is not None:
            verify_input.grammar.apply_vocab_mask(
                logits=logits_output.next_token_logits, vocab_mask=vocab_mask
            )

        candidates = draft_tokens
        new_seq_lens = None
        if (
            sampling_info is not None
            and not sampling_info.is_all_greedy
            and is_dflash_sampling_verify_available()
        ):
            if (
                can_use_sparse_tp_verify
                and logits_output.local_logits is not None
                and logits_output.next_token_logits is None
            ):
                assert lm_shard is not None and self._selector_sample is not None
                accept_len, bonus = (
                    compute_dflash_sparse_tp_sampling_correct_drafts_and_bonus(
                        candidates=candidates,
                        local_logits=logits_output.local_logits,
                        valid_vocab_cols=int(lm_shard.num_org_elements),
                        shard_vocab_start=int(lm_shard.org_vocab_start_index),
                        sampling_info=sampling_info,
                        max_top_k=int(draft_input.max_top_k),
                        uniform_top_k_value=draft_input.uniform_top_k_value,
                        sampling_positions=positions_2d[:, 0],
                        selector_candidate_ids=self._selector_sample[0],
                        selector_q_rows=self._selector_sample[1],
                        tp_group=get_tp_group(),
                        final_logit_softcapping=getattr(
                            getattr(target_model, "logits_processor", None),
                            "final_logit_softcapping",
                            None,
                        ),
                    )
                )
            else:
                accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                    sampling_positions=positions_2d[:, 0],
                    selector_candidate_ids=(
                        None
                        if self._selector_sample is None
                        else self._selector_sample[0]
                    ),
                    selector_q_rows=(
                        None
                        if self._selector_sample is None
                        else self._selector_sample[1]
                    ),
                )
            accept_len, bonus = synchronize_dflash_sampling_results(
                correct_len=accept_len,
                bonus=bonus,
                tp_group=get_tp_group(),
            )
            commit_lens = accept_len.to(torch.int32) + 1  # [bs]
            out_tokens = torch.zeros(
                (bs, int(self.block_size)), dtype=torch.int64, device=device
            )
            if eff_block > 1:
                out_tokens[:, : eff_block - 1].copy_(candidates[:, 1:])
            out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus[:, None])
        else:
            if logits_output.greedy_token_ids is not None:
                target_predict = logits_output.greedy_token_ids.view(bs, eff_block)
            else:
                target_predict = torch.argmax(
                    logits_output.next_token_logits, dim=-1
                ).view(bs, eff_block)
            if self._use_triton_accept_bonus:
                try:
                    (
                        accept_len,
                        commit_lens,
                        bonus,
                        out_tokens,
                        new_seq_lens,
                    ) = self._next_accept_bonus_buffers(bs)
                    _compute_dflash_accept_bonus_triton_unchecked(
                        candidates=candidates,
                        target_top1=target_predict,
                        accept_lens_out=accept_len,
                        commit_lens_out=commit_lens,
                        bonus_ids_out=bonus,
                        out_tokens_out=out_tokens,
                        prefix_lens=prefix_lens,
                        new_seq_lens_out=new_seq_lens,
                    )
                except Exception as e:
                    self._use_triton_accept_bonus = False
                    logger.warning(
                        "DFLASH Triton accept/bonus failed; falling back to eager path: %s",
                        e,
                    )
                    accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                        candidates=candidates,
                        target_predict=target_predict,
                    )
                    commit_lens = accept_len.to(torch.int32) + 1  # [bs]
                    out_tokens = torch.zeros(
                        (bs, int(self.block_size)),
                        dtype=torch.int64,
                        device=device,
                    )
                    if eff_block > 1:
                        out_tokens[:, : eff_block - 1].copy_(candidates[:, 1:])
                    out_tokens.scatter_(
                        1, accept_len.to(torch.int64)[:, None], bonus[:, None]
                    )
            else:
                accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=candidates,
                    target_predict=target_predict,
                )
                commit_lens = accept_len.to(torch.int32) + 1  # [bs]
                out_tokens = torch.zeros(
                    (bs, int(self.block_size)), dtype=torch.int64, device=device
                )
                if eff_block > 1:
                    out_tokens[:, : eff_block - 1].copy_(candidates[:, 1:])
                out_tokens.scatter_(
                    1, accept_len.to(torch.int64)[:, None], bonus[:, None]
                )

        if need_mamba_verify_commit:
            assert seq_lens_pre_verify is not None
            self._update_target_mamba_state_after_verify(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                commit_lens=commit_lens,
            )
        if hasattr(target_model, "commit_verify_sconv"):
            target_model.commit_verify_sconv(batch.req_pool_indices, commit_lens)

        if new_seq_lens is None:
            new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            on_publish(new_seq_lens)

        # --- 3) Materialize committed verify-input tokens into draft KV cache.
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "DFLASH verify requires target hidden states, but got None."
            )
        hidden = hidden.view(bs, eff_block, -1)

        self._append_target_hidden_to_draft_kv_by_loc(
            target_hidden=hidden.reshape(-1, hidden.shape[-1]),
            cache_loc=verify_out_cache_loc,
            cache_loc_2d=verify_out_cache_loc_2d,
            positions=positions,
            commit_lens=commit_lens,
        )
        if hasattr(self.draft_model, "store_verify_commit"):
            self.draft_model.store_verify_commit(
                req_pool_indices=batch.req_pool_indices,
                verify_hidden=hidden,
                commit_lens=commit_lens,
                stride=eff_block,
            )

        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None

        next_draft_input = self._make_next_draft_input_decode(
            bonus_tokens=bonus,
            new_seq_lens=new_seq_lens,
        )

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.block_size),
            # The non-overlap (sync) scheduler path advances batch.seq_lens
            # from the result; overlap carries it via next_draft_input instead.
            new_seq_lens=new_seq_lens,
        )
