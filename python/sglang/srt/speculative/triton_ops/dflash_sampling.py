import torch
import triton
import triton.language as tl


@triton.jit
def _chain_speculative_sampling_kernel(
    predicts_ptr,
    accept_index_ptr,
    accept_token_num_ptr,
    candidates_ptr,
    retrieve_index_ptr,
    uniform_samples_ptr,
    uniform_final_ptr,
    target_probs_ptr,
    draft_probs_ptr,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uniform_b,
    stride_uniform_s,
    stride_target_b,
    stride_target_s,
    stride_target_v,
    stride_draft_b,
    stride_draft_s,
    stride_draft_v,
    num_slots: tl.constexpr,
    vocab_size: tl.constexpr,
    block_v: tl.constexpr,
):
    """Lossless classic speculative sampling for one linear draft chain."""
    batch = tl.program_id(0)
    current_prob_row = 0

    candidate_base = candidates_ptr + batch * stride_cand_b
    retrieve_base = retrieve_index_ptr + batch * stride_idx_b
    uniform_base = uniform_samples_ptr + batch * stride_uniform_b

    root_index = tl.load(retrieve_base)
    tl.store(accept_index_ptr + batch * stride_idx_b, root_index)
    last_accepted_index = root_index
    num_accepted = 0

    slot = 1
    keep_verifying = 1
    while (slot < num_slots) and (keep_verifying == 1):
        draft_token = tl.load(candidate_base + slot * stride_cand_s)
        target_offset = (
            batch * stride_target_b
            + current_prob_row * stride_target_s
            + draft_token * stride_target_v
        )
        draft_offset = (
            batch * stride_draft_b
            + current_prob_row * stride_draft_s
            + draft_token * stride_draft_v
        )
        target_probability = tl.load(target_probs_ptr + target_offset)
        draft_probability = tl.load(draft_probs_ptr + draft_offset)
        coin = tl.load(uniform_base + (slot - 1) * stride_uniform_s)

        if coin * draft_probability < target_probability:
            num_accepted += 1
            current_prob_row = slot
            tl.store(predicts_ptr + last_accepted_index, draft_token)
            current_index = tl.load(retrieve_base + slot * stride_idx_s)
            tl.store(
                accept_index_ptr + batch * stride_idx_b + num_accepted * stride_idx_s,
                current_index,
            )
            last_accepted_index = current_index
            slot += 1
        else:
            keep_verifying = 0

    tl.store(accept_token_num_ptr + batch, num_accepted)

    # If every draft is accepted, sample the bonus from target p. Otherwise,
    # sample from normalized relu(p-q), as required by lossless verification.
    all_drafts_accepted = keep_verifying
    target_base = (
        target_probs_ptr + batch * stride_target_b + current_prob_row * stride_target_s
    )
    # On the all-accepted path current_prob_row is the target-only bonus row.
    # This draft pointer is out of range conceptually, but that branch never loads it.
    draft_base = (
        draft_probs_ptr + batch * stride_draft_b + current_prob_row * stride_draft_s
    )

    normalizer = 0.0
    for vocab_start in range(0, vocab_size, block_v):
        offsets = vocab_start + tl.arange(0, block_v)
        mask = offsets < vocab_size
        target_probability = tl.load(
            target_base + offsets * stride_target_v, mask=mask, other=0.0
        )
        if all_drafts_accepted:
            residual = target_probability
        else:
            draft_probability = tl.load(
                draft_base + offsets * stride_draft_v, mask=mask, other=0.0
            )
            draft_probability = tl.where(
                draft_probability == draft_probability, draft_probability, 0.0
            )
            residual = tl.maximum(target_probability - draft_probability, 0.0)
        normalizer += tl.sum(residual)

    target_uniform = tl.load(uniform_final_ptr + batch) * normalizer
    cumulative = 0.0
    final_token = vocab_size - 1
    found = 0
    for vocab_start in range(0, vocab_size, block_v):
        if found == 0:
            offsets = vocab_start + tl.arange(0, block_v)
            mask = offsets < vocab_size
            target_probability = tl.load(
                target_base + offsets * stride_target_v, mask=mask, other=0.0
            )
            if all_drafts_accepted:
                residual = target_probability
            else:
                draft_probability = tl.load(
                    draft_base + offsets * stride_draft_v, mask=mask, other=0.0
                )
                draft_probability = tl.where(
                    draft_probability == draft_probability, draft_probability, 0.0
                )
                residual = tl.maximum(target_probability - draft_probability, 0.0)

            cdf = cumulative + tl.cumsum(residual, axis=0)
            matches = cdf > target_uniform
            if tl.max(matches, axis=0):
                final_token = vocab_start + tl.argmax(matches.to(tl.int32), axis=0)
                found = 1
            cumulative += tl.sum(residual)

    tl.store(predicts_ptr + last_accepted_index, final_token)


def chain_speculative_sampling_triton(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
) -> None:
    """Verify a DFlash2 path with its selector distribution in one program/request."""
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    _chain_speculative_sampling_kernel[(batch_size,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrieve_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        candidates.stride(0),
        candidates.stride(1),
        retrieve_index.stride(0),
        retrieve_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        num_slots=num_slots,
        vocab_size=vocab_size,
        block_v=4096,
    )


@triton.jit
def _sparse_chain_speculative_sampling_kernel(
    correct_len_out_ptr,
    bonus_out_ptr,
    candidates_ptr,
    uniform_samples_ptr,
    uniform_final_ptr,
    target_ids_ptr,
    target_probs_ptr,
    draft_ids_ptr,
    draft_probs_ptr,
    stride_cand_b,
    stride_cand_s,
    stride_u_b,
    stride_u_s,
    stride_tid_b,
    stride_tid_s,
    stride_tid_k,
    stride_tp_b,
    stride_tp_s,
    stride_tp_k,
    stride_did_b,
    stride_did_s,
    stride_did_k,
    stride_dp_b,
    stride_dp_s,
    stride_dp_k,
    NUM_SLOTS: tl.constexpr,
    K_T: tl.constexpr,
    BK_T: tl.constexpr,
    K_D: tl.constexpr,
    BK_D: tl.constexpr,
):
    """Exact lossless speculative sampling directly on sparse target/draft supports.

    Because p(v) == 0 for every token outside target_ids[b, row, :K_T], the
    rejection probability p(draft_tok)/q(draft_tok) and the residual
    relu(p(v) - q(v)) depend exclusively on target_ids and draft_ids — zero
    full-vocabulary tensor or scan is ever needed.
    """
    batch = tl.program_id(0)
    offs_t = tl.arange(0, BK_T)
    mask_t = offs_t < K_T
    offs_d = tl.arange(0, BK_D)
    mask_d = offs_d < K_D

    current_row = 0
    num_accepted = 0
    slot = 1
    keep_verifying = 1
    while (slot < NUM_SLOTS) and (keep_verifying == 1):
        draft_tok = tl.load(
            candidates_ptr + batch * stride_cand_b + slot * stride_cand_s
        )
        t_ids = tl.load(
            target_ids_ptr
            + batch * stride_tid_b
            + current_row * stride_tid_s
            + offs_t * stride_tid_k,
            mask=mask_t,
            other=-1,
        )
        t_probs = tl.load(
            target_probs_ptr
            + batch * stride_tp_b
            + current_row * stride_tp_s
            + offs_t * stride_tp_k,
            mask=mask_t,
            other=0.0,
        )
        p_val = tl.sum(tl.where((t_ids == draft_tok) & mask_t, t_probs, 0.0), axis=0)

        d_ids = tl.load(
            draft_ids_ptr
            + batch * stride_did_b
            + current_row * stride_did_s
            + offs_d * stride_did_k,
            mask=mask_d,
            other=-1,
        )
        d_probs = tl.load(
            draft_probs_ptr
            + batch * stride_dp_b
            + current_row * stride_dp_s
            + offs_d * stride_dp_k,
            mask=mask_d,
            other=0.0,
        )
        d_probs = tl.where(d_probs == d_probs, d_probs, 0.0)
        q_val = tl.sum(tl.where((d_ids == draft_tok) & mask_d, d_probs, 0.0), axis=0)

        coin = tl.load(
            uniform_samples_ptr + batch * stride_u_b + (slot - 1) * stride_u_s
        )
        if coin * q_val < p_val:
            num_accepted += 1
            current_row = slot
            slot += 1
        else:
            keep_verifying = 0

    tl.store(correct_len_out_ptr + batch, num_accepted)

    all_drafts_accepted = keep_verifying
    t_row_ids_base = target_ids_ptr + batch * stride_tid_b + current_row * stride_tid_s
    t_ids = tl.load(t_row_ids_base + offs_t * stride_tid_k, mask=mask_t, other=-1)
    t_probs = tl.load(
        target_probs_ptr
        + batch * stride_tp_b
        + current_row * stride_tp_s
        + offs_t * stride_tp_k,
        mask=mask_t,
        other=0.0,
    )
    if all_drafts_accepted == 1:
        residual = tl.where(mask_t, t_probs, 0.0)
    else:
        d_ids = tl.load(
            draft_ids_ptr
            + batch * stride_did_b
            + current_row * stride_did_s
            + offs_d * stride_did_k,
            mask=mask_d,
            other=-1,
        )
        d_probs = tl.load(
            draft_probs_ptr
            + batch * stride_dp_b
            + current_row * stride_dp_s
            + offs_d * stride_dp_k,
            mask=mask_d,
            other=0.0,
        )
        d_probs = tl.where(d_probs == d_probs, d_probs, 0.0)
        match_2d = (
            (t_ids[:, None] == d_ids[None, :]) & mask_t[:, None] & mask_d[None, :]
        )
        q_for_t = tl.sum(tl.where(match_2d, d_probs[None, :], 0.0), axis=1)
        residual = tl.where(mask_t, tl.maximum(t_probs - q_for_t, 0.0), 0.0)

    normalizer = tl.sum(residual, axis=0)
    if normalizer > 0.0:
        target_uniform = tl.load(uniform_final_ptr + batch) * normalizer
        cdf = tl.cumsum(residual, axis=0)
        matches = (cdf > target_uniform) & mask_t
        if tl.max(matches.to(tl.int32), axis=0) > 0:
            pick_idx = tl.min(tl.where(matches, offs_t, BK_T), axis=0)
        else:
            pick_idx = tl.max(
                tl.where((residual > 0.0) & mask_t, offs_t, 0), axis=0
            )
    else:
        pick_idx = tl.argmax(tl.where(mask_t, t_probs, -1.0), axis=0)

    final_token = tl.load(t_row_ids_base + pick_idx * stride_tid_k)
    tl.store(bonus_out_ptr + batch, final_token)


def sparse_chain_speculative_sampling_triton(
    *,
    candidates: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_ids: torch.Tensor,
    target_probs: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify a DFlash2 chain directly on sparse top-k target & draft supports."""
    batch_size, num_slots = candidates.shape
    k_t = int(target_ids.shape[-1])
    k_d = int(draft_ids.shape[-1])
    if k_t <= 0 or k_t > 128 or k_d <= 0 or k_d > 64:
        raise ValueError(
            f"sparse_chain_speculative_sampling_triton supports K_T<=128, K_D<=64; got {k_t}, {k_d}"
        )
    device = candidates.device
    correct_len = torch.empty((batch_size,), dtype=torch.int32, device=device)
    bonus = torch.empty((batch_size,), dtype=torch.int64, device=device)
    bk_t = max(16, triton.next_power_of_2(k_t))
    bk_d = max(16, triton.next_power_of_2(k_d))
    _sparse_chain_speculative_sampling_kernel[(batch_size,)](
        correct_len,
        bonus,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_ids,
        target_probs,
        draft_ids,
        draft_probs,
        candidates.stride(0),
        candidates.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_ids.stride(0),
        target_ids.stride(1),
        target_ids.stride(2),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_ids.stride(0),
        draft_ids.stride(1),
        draft_ids.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        NUM_SLOTS=num_slots,
        K_T=k_t,
        BK_T=bk_t,
        K_D=k_d,
        BK_D=bk_d,
        num_warps=4,
    )
    return correct_len, bonus
