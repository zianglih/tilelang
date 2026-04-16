"""
TopK selector with in-kernel DSM/TBC hierarchical summarize.

Implementation overview
-----------------------
This module implements a two-stage TopK selection kernel in TileLang for long
sequence routing workloads (DeepSeek-style expert/gate index selection) with
the following goals:

1) Keep all TopK work inside a single kernel launch.
2) Use thread block clusters (TBC) so one cluster handles one logical row.
3) Use distributed shared memory (DSM) to merge per-CTA partial TopK results.
4) Support deterministic and non-deterministic tie modes.

Execution model
---------------
- The kernel is launched with `cluster_dims=(tbc_blocks, 1, 1)`.
- One cluster handles one input row (sequence).
- Each CTA in the cluster handles one shard of that row.
- For `tbc_blocks == 1`, the kernel uses a direct fast path and writes local
  TopK results to output without any inter-CTA reduction.

Data layout and key buffers
---------------------------
- `s_partial_idx[topk]`:
  Local per-CTA TopK candidate indices after local stage-1 + stage-2 refine.
- `s_partial_key32[topk]`:
  Canonicalized sortable 32-bit keys for `s_partial_idx`.
- `s_summary_idx[2*topk]`:
  Pairwise reduction scratch (local candidates + one peer CTA candidates).
- `s_summary_stage2_key[2, SMEM_INPUT_SIZE]`:
  Ping-pong key buffer for stage-2 radix refinement in the reducer.
- `s_input_idx[2, SMEM_INPUT_SIZE]`:
  Ping-pong candidate index buffer for stage-2 refinement.

The kernel uses two value transforms:
- `convert_to_uint16()` for fast coarse histogram binning (stage-1).
- `convert_to_uint32()` for stable 32-bit radix refinement (stage-2).

Local per-CTA TopK (stage-1 and local refine)
---------------------------------------------
Each CTA performs:
- Coarse histogram over its shard to find threshold bin.
- Candidate compaction for bins above/equal threshold.
- Optional local deterministic tie sorting only when `tbc_blocks == 1`
  (avoids paying fixed-size tie sort twice in clustered mode).
- Produces `s_partial_idx` as local TopK summary for that CTA shard.

DSM + hierarchical in-cluster summarize
---------------------------------------
Clustered mode (`tbc_blocks > 1`) performs tree reduction:

- Round 0 (`stride=1`): ranks `0,2,4,6,...` reduce with `1,3,5,7,...`.
- Round 1 (`stride=2`): ranks `0,4,8,...` reduce with `2,6,10,...`.
- Round 2 (`stride=4`): rank `0` reduces with `4` (for 8-CTA cluster).
- Continues doubling stride until `stride >= tbc_blocks`.

Each pairwise reduction step is implemented by `_hierarchical_reduce_pair`:
- Gather `local(topk) + peer(topk)` into `s_summary_idx` via DSM load.
- Run stage-1 histogram thresholding over `2*topk` candidates.
- Run stage-2 key-based radix refinement from shared key/index buffers.
- Write merged TopK back into local `s_partial_idx`.
- Refresh `s_partial_key32` for the next tree level.

After all tree levels, rank 0 writes final `s_partial_idx` to global output.
`T.cluster_sync()` barriers are used between rounds to ensure DSM safety and
to keep peer CTAs alive until all dependent reads are complete.

Deterministic tie behavior
--------------------------
Tie modes:
- `none`  -> no deterministic ordering requirement.
- `small` -> deterministic tie preference for smaller index first.
- `large` -> deterministic tie preference for larger index first.

In clustered mode, deterministic tie work is concentrated in the reducer path
to avoid duplicated fixed-size tie sorting in both local and summary passes.

Design-B key caching
--------------------
Summary stage-2 avoids global `input[...]` reload by carrying canonicalized
keys in shared memory (`s_summary_stage2_key`). This reduces global memory
traffic in the most expensive refinement path.

Constraints and assumptions
---------------------------
- Intended for Blackwell-class hardware using cluster + DSM features.
- `SMEM_INPUT_SIZE` is fixed to 8192 to absorb large tie buckets.
- `DEFAULT_TBC_BLOCKS` controls host policy; runtime `tbc_blocks` is bounded by
  `_max_supported_tbc_blocks(starts, ends, topk)`.
- Stage-1/2 use histogram + atomics, so hot bins can still introduce
  contention; tree reduction mainly addresses rank-0-only bottleneck.

Practical note
--------------
The algorithm guarantees TopK set correctness. Exact output ordering in tie
heavy regions depends on tie mode and whether deterministic path is enabled.
"""

import torch
import tilelang
import tilelang.language as T

pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

TIE_BREAK_NONE = 0
TIE_BREAK_SMALL = 1
TIE_BREAK_LARGE = 2
DEFAULT_TBC_BLOCKS = 8

_DSM_SUMMARY_SOURCE = r"""
extern "C" __device__ __forceinline__ unsigned int tl_cvta_to_shared_u32(const void* ptr) {
  unsigned long long smem_u64;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(smem_u64) : "l"(ptr));
  return static_cast<unsigned int>(smem_u64);
}

extern "C" __device__ __forceinline__ int tl_dsm_load_i32(const int* local_base, int peer_rank, int offset) {
  unsigned int local_addr = tl_cvta_to_shared_u32(local_base + offset);
  unsigned int remote_addr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_addr) : "r"(local_addr), "r"(peer_rank));
  int value;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(value) : "r"(remote_addr));
  return value;
}

extern "C" __device__ __forceinline__ unsigned int tl_dsm_load_u32(
    const unsigned int* local_base, int peer_rank, int offset) {
  unsigned int local_addr = tl_cvta_to_shared_u32(local_base + offset);
  unsigned int remote_addr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_addr) : "r"(local_addr), "r"(peer_rank));
  unsigned int value;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(value) : "r"(remote_addr));
  return value;
}
"""


def _normalize_tie_break(tie_break):
    if isinstance(tie_break, str):
        key = tie_break.strip().lower()
        mapping = {
            "none": TIE_BREAK_NONE,
            "small": TIE_BREAK_SMALL,
            "large": TIE_BREAK_LARGE,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported tie_break mode: {tie_break}")
        return mapping[key]

    if isinstance(tie_break, int) and tie_break in (TIE_BREAK_NONE, TIE_BREAK_SMALL, TIE_BREAK_LARGE):
        return tie_break

    raise ValueError(f"Unsupported tie_break mode: {tie_break}")


def _max_supported_tbc_blocks(starts, ends, topk):
    min_tokens = int(torch.min((ends - starts).to(torch.int64)).item())
    if min_tokens <= topk:
        raise ValueError(f"Each range must be strictly larger than topk, got min range {min_tokens} <= topk {topk}")
    # This radix-select kernel requires range_len > topk.
    # Keep the cluster width under that boundary per split.
    return max(1, (min_tokens - 1) // topk)


def _select_tbc_blocks(starts, ends, topk):
    max_tbc_blocks = _max_supported_tbc_blocks(starts, ends, topk)
    if max_tbc_blocks < 2:
        raise ValueError(f"TBC partitioning requires each range to be > 2 * topk, got max_tbc_blocks={max_tbc_blocks} for topk={topk}")
    return min(DEFAULT_TBC_BLOCKS, max_tbc_blocks)


def convert_to_uint16(x):
    hval = T.cast(x, T.float16)
    bits_uint = T.reinterpret(hval, T.uint16)
    bits_uint = T.if_then_else(x < 0, ~bits_uint & (0xFFFF), bits_uint | (0x8000))
    return bits_uint >> 8


def convert_to_uint32(x):
    bits_uint = T.reinterpret(x, T.uint32)
    bits_uint = T.if_then_else(
        x < 0,
        ~bits_uint & T.cast((0xFFFFFFFF), T.uint32),
        bits_uint | T.cast((0x80000000), T.uint32),
    )
    return bits_uint


@T.macro
def _hierarchical_reduce_pair(
    peer_rank,
    input,
    l_src_row,
    seq_len,
    topk,
    BLOCK_SIZE,
    REDUCE_CANDIDATE_LEN,
    RADIX,
    SMEM_INPUT_SIZE,
    BITONIC_SORT_ITERS,
    tie_break,
    deterministic_enabled,
    tx,
    s_summary_idx,
    s_partial_idx,
    s_partial_key32,
    s_histogram,
    s_num_input,
    s_threshold_bin_id,
    s_input_idx,
    s_summary_stage2_key,
):
    l_new_topk = T.alloc_var(T.int32)
    l_threshold_bin_id = T.alloc_var(T.int32)
    l_bin_id32 = T.alloc_var(T.int32)
    l_val = T.alloc_var(T.int32)
    l_num_input = T.alloc_var(T.int32)
    l_start_pos = T.alloc_var(T.int32)
    l_key32 = T.alloc_var(T.uint32)
    l_num_ties = T.alloc_var(T.int32)
    l_tie_start_pos = T.alloc_var(T.int32)
    l_selected_pos = T.alloc_var(T.int32)
    l_sort_lhs = T.alloc_var(T.int32)
    l_sort_rhs = T.alloc_var(T.int32)
    l_src_idx = T.alloc_var(T.int32)
    l_peer_offset = T.alloc_var(T.int32)
    l_candidate_idx = T.alloc_var(T.int32)
    l_out_pos = T.alloc_var(T.int32)
    pos = T.alloc_var(T.int32)

    # Gather local + peer partial candidates into one 2*topk scratch.
    for s in T.serial(T.ceildiv(REDUCE_CANDIDATE_LEN, BLOCK_SIZE)):
        l_candidate_idx = s * BLOCK_SIZE + tx
        if l_candidate_idx < REDUCE_CANDIDATE_LEN:
            if l_candidate_idx < topk:
                s_summary_idx[l_candidate_idx] = s_partial_idx[l_candidate_idx]
            else:
                l_peer_offset = l_candidate_idx - topk
                s_summary_idx[l_candidate_idx] = T.call_extern(
                    "tl_dsm_load_i32",
                    T.access_ptr(s_partial_idx, "r"),
                    peer_rank,
                    l_peer_offset,
                    dtype=T.int32,
                )
    T.sync_threads()

    # Reset local output buffer for this pairwise reduction.
    for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
        l_candidate_idx = s * BLOCK_SIZE + tx
        if l_candidate_idx < topk:
            s_partial_idx[l_candidate_idx] = T.cast(-1, T.int32)
    T.sync_threads()

    # Reduction stage-1 over 2*topk candidates.
    l_new_topk = topk
    T.fill(s_histogram, 0)
    T.fill(s_num_input[0], 0)
    T.sync_threads()

    for s in T.serial(T.ceildiv(REDUCE_CANDIDATE_LEN, BLOCK_SIZE)):
        input_idx = s * BLOCK_SIZE + tx
        l_src_idx = T.cast(-1, T.int32)
        if input_idx < REDUCE_CANDIDATE_LEN:
            l_src_idx = s_summary_idx[input_idx]

        if l_src_idx >= 0 and l_src_idx < seq_len:
            inval_int16 = convert_to_uint16(input[l_src_row, l_src_idx])
            T.atomic_add(s_histogram[inval_int16], 1)
    T.sync_threads()

    if tx < RADIX:
        for i in T.serial(8):
            offset = 1 << i
            T.sync_threads(3, RADIX)
            if tx < RADIX - offset:
                l_val = s_histogram[tx] + s_histogram[tx + offset]
            T.sync_threads(3, RADIX)
            if tx < RADIX - offset:
                s_histogram[tx] = l_val

        T.sync_threads(3, RADIX)
        if s_histogram[tx] > l_new_topk and s_histogram[tx + 1] <= l_new_topk:
            s_threshold_bin_id[0] = tx
    T.sync_threads()
    l_threshold_bin_id = s_threshold_bin_id[0]
    l_new_topk = l_new_topk - s_histogram[l_threshold_bin_id + 1]
    T.sync_threads()

    for s in T.serial(T.ceildiv(REDUCE_CANDIDATE_LEN, BLOCK_SIZE)):
        T.sync_threads()
        input_idx = s * BLOCK_SIZE + tx
        l_src_idx = T.cast(-1, T.int32)
        if input_idx < REDUCE_CANDIDATE_LEN:
            l_src_idx = s_summary_idx[input_idx]

        if l_src_idx >= 0 and l_src_idx < seq_len:
            bin_id = convert_to_uint16(input[l_src_row, l_src_idx])
            l_bin_id32 = T.cast(bin_id, T.int32)
            if l_bin_id32 > l_threshold_bin_id:
                pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True)
                if pos < topk:
                    s_partial_idx[pos] = l_src_idx
            elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                pos = T.atomic_add(s_num_input[0], 1, return_prev=True)
                if pos < SMEM_INPUT_SIZE:
                    s_input_idx[0, pos] = l_src_idx
                    if input_idx < topk:
                        s_summary_stage2_key[0, pos] = s_partial_key32[input_idx]
                    else:
                        l_peer_offset = input_idx - topk
                        s_summary_stage2_key[0, pos] = T.call_extern(
                            "tl_dsm_load_u32",
                            T.access_ptr(s_partial_key32, "r"),
                            peer_rank,
                            l_peer_offset,
                            dtype=T.uint32,
                        )

    # Reduction stage-2 tail refinement.
    for round in T.serial(4):
        if l_new_topk <= 0:
            break

        r_idx = round % 2
        l_start_pos = topk - l_new_topk

        T.sync_threads()
        T.fill(s_histogram, 0)
        if tx == 0:
            s_num_input[r_idx ^ 1] = 0
        T.sync_threads()

        l_num_input = s_num_input[r_idx]
        for s in T.serial(T.ceildiv(l_num_input, BLOCK_SIZE)):
            if s * BLOCK_SIZE + tx < l_num_input:
                l_key32 = s_summary_stage2_key[r_idx, s * BLOCK_SIZE + tx]
                l_bin_id32 = T.cast(
                    ((l_key32 >> (24 - round * 8)) & T.cast(0xFF, T.uint32)),
                    T.int32,
                )
                T.atomic_add(s_histogram[l_bin_id32], 1)
        T.sync_threads()

        if tx < RADIX:
            for i in T.serial(8):
                offset = 1 << i
                T.sync_threads(3, RADIX)
                if tx < RADIX - offset:
                    l_val = s_histogram[tx] + s_histogram[tx + offset]
                T.sync_threads(3, RADIX)
                if tx < RADIX - offset:
                    s_histogram[tx] = l_val

            T.sync_threads(3, RADIX)
            if s_histogram[tx] > l_new_topk and s_histogram[tx + 1] <= l_new_topk:
                s_threshold_bin_id[0] = tx
        T.sync_threads()

        l_threshold_bin_id = s_threshold_bin_id[0]
        l_new_topk = l_new_topk - s_histogram[l_threshold_bin_id + 1]
        T.sync_threads()

        for s in T.serial(T.ceildiv(l_num_input, BLOCK_SIZE)):
            T.sync_threads()
            if s * BLOCK_SIZE + tx < l_num_input:
                l_key32 = s_summary_stage2_key[r_idx, s * BLOCK_SIZE + tx]
                l_bin_id32 = T.cast(
                    ((l_key32 >> (24 - round * 8)) & T.cast(0xFF, T.uint32)),
                    T.int32,
                )
                if l_bin_id32 > l_threshold_bin_id:
                    pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                    if pos < topk:
                        s_partial_idx[pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                    if round == 3:
                        if deterministic_enabled:
                            pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                            if pos < SMEM_INPUT_SIZE:
                                s_input_idx[r_idx ^ 1, pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                                s_summary_stage2_key[r_idx ^ 1, pos] = l_key32
                        else:
                            l_out_pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                            if l_out_pos < topk:
                                s_partial_idx[l_out_pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                    else:
                        pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                        s_input_idx[r_idx ^ 1, pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                        s_summary_stage2_key[r_idx ^ 1, pos] = l_key32

        if round == 3 and deterministic_enabled and l_new_topk > 0:
            T.sync_threads()
            l_num_ties = s_num_input[r_idx ^ 1]

            for s in T.serial(T.ceildiv(SMEM_INPUT_SIZE, BLOCK_SIZE)):
                l_candidate_idx = s * BLOCK_SIZE + tx
                if l_candidate_idx < SMEM_INPUT_SIZE and l_candidate_idx >= l_num_ties:
                    s_input_idx[r_idx ^ 1, l_candidate_idx] = T.cast(0x7FFFFFFF, T.int32)
            T.sync_threads()

            for i1 in T.serial(BITONIC_SORT_ITERS):
                for i2 in T.serial(i1 + 1):
                    gap = 1 << (i1 - i2)
                    direction_mask = 1 << (i1 + 1)
                    for s in T.serial(T.ceildiv(SMEM_INPUT_SIZE, BLOCK_SIZE)):
                        l_candidate_idx = s * BLOCK_SIZE + tx
                        l_peer_offset = l_candidate_idx ^ gap
                        if (
                            l_candidate_idx < SMEM_INPUT_SIZE
                            and l_peer_offset < SMEM_INPUT_SIZE
                            and l_candidate_idx < l_peer_offset
                        ):
                            l_sort_lhs = s_input_idx[r_idx ^ 1, l_candidate_idx]
                            l_sort_rhs = s_input_idx[r_idx ^ 1, l_peer_offset]
                            if (l_candidate_idx & direction_mask) == 0:
                                if l_sort_lhs > l_sort_rhs:
                                    s_input_idx[r_idx ^ 1, l_candidate_idx] = l_sort_rhs
                                    s_input_idx[r_idx ^ 1, l_peer_offset] = l_sort_lhs
                            else:
                                if l_sort_lhs < l_sort_rhs:
                                    s_input_idx[r_idx ^ 1, l_candidate_idx] = l_sort_rhs
                                    s_input_idx[r_idx ^ 1, l_peer_offset] = l_sort_lhs
                    T.sync_threads()

            l_tie_start_pos = l_start_pos + s_histogram[l_threshold_bin_id + 1]
            for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                l_candidate_idx = s * BLOCK_SIZE + tx
                if l_candidate_idx < l_new_topk and l_candidate_idx < l_num_ties:
                    if tie_break == TIE_BREAK_SMALL:
                        l_selected_pos = l_candidate_idx
                    else:
                        l_selected_pos = l_num_ties - 1 - l_candidate_idx
                    l_out_pos = l_tie_start_pos + l_candidate_idx
                    if l_out_pos < topk and l_selected_pos >= 0 and l_selected_pos < l_num_ties:
                        s_partial_idx[l_out_pos] = s_input_idx[r_idx ^ 1, l_selected_pos]

    # Refresh local keys for the next tree-reduction level.
    for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
        l_candidate_idx = s * BLOCK_SIZE + tx
        if l_candidate_idx < topk:
            l_src_idx = s_partial_idx[l_candidate_idx]
            if l_src_idx >= 0 and l_src_idx < seq_len:
                s_partial_key32[l_candidate_idx] = convert_to_uint32(input[l_src_row, l_src_idx])
            else:
                s_partial_key32[l_candidate_idx] = T.cast(0, T.uint32)
    T.sync_threads()


@tilelang.jit(pass_configs=pass_configs)
def tl_topk_impl(
    topk,
    tie_break=TIE_BREAK_NONE,
    tbc_blocks=1,
    in_dtype=T.float32,
    out_dtype=T.int32,
):
    tie_break = _normalize_tie_break(tie_break)
    # tie_break is a Python constant captured at JIT time.
    # When tie_break == none, deterministic code paths are compiled out.
    deterministic_enabled = tie_break != TIE_BREAK_NONE
    tbc_blocks = int(tbc_blocks)
    if DEFAULT_TBC_BLOCKS == 1:
        # Keep clustered design disabled when default policy is single-block.
        tbc_blocks = 1
    if tbc_blocks < 1:
        raise ValueError(f"tbc_blocks must be >= 1, got {tbc_blocks}")
    # For clustered mode (tbc_blocks > 1), keep deterministic tie sorting only in
    # the summary pass to avoid paying the fixed 8K bitonic cost twice.
    local_deterministic_sort = deterministic_enabled and tbc_blocks == 1

    src_batch = T.dynamic("src_batch")
    seq_len = T.dynamic("seq_len")
    RADIX = 1 << 8
    BLOCK_SIZE = 1024
    REDUCE_CANDIDATE_LEN = topk * 2
    # Larger tie bucket to avoid shared-memory overflow at long sequence lengths
    # (e.g. 512k/1m) under wider cluster partitioning.
    SMEM_INPUT_SIZE = 8192
    BITONIC_SORT_ITERS = 13  # log2(8192)

    @T.prim_func
    def tl_topk_kernel(
        input: T.Tensor[(src_batch, seq_len), in_dtype],
        index: T.Tensor[(src_batch, topk), out_dtype],
        starts: T.Tensor[(src_batch), out_dtype],
        ends: T.Tensor[(src_batch), out_dtype],
    ):
        with T.Kernel(
            src_batch * tbc_blocks,
            threads=BLOCK_SIZE,
            cluster_dims=(tbc_blocks, 1, 1),
            prelude=_DSM_SUMMARY_SOURCE,
        ) as (bx):
            tx = T.get_thread_binding()

            s_threshold_bin_id = T.alloc_shared([1], T.int32)
            s_histogram = T.alloc_shared([RADIX + 1], T.int32)
            s_num_input = T.alloc_shared([2], T.int32)
            s_input_idx = T.alloc_shared([2, SMEM_INPUT_SIZE], T.int32)
            s_partial_idx = T.alloc_shared([topk], T.int32)
            s_summary_idx = T.alloc_shared([REDUCE_CANDIDATE_LEN], T.int32)
            # Keep clustered metadata buffers unconditional to avoid control-flow
            # lowering inconsistencies when tbc_blocks is specialized.
            s_partial_key32 = T.alloc_shared([topk], T.uint32)
            s_summary_stage2_key = T.alloc_shared([2, SMEM_INPUT_SIZE], T.uint32)

            l_threshold_bin_id = T.alloc_var(T.int32)
            l_new_topk = T.alloc_var(T.int32)
            l_num_input = T.alloc_var(T.int32)
            l_bin_id32 = T.alloc_var(T.int32)
            l_val = T.alloc_var(T.int32)
            l_start_pos = T.alloc_var(T.int32)
            l_start_idx = T.alloc_var(T.int32)
            l_end_idx = T.alloc_var(T.int32)
            l_key32 = T.alloc_var(T.uint32)
            l_out_pos = T.alloc_var(T.int32)
            l_num_ties = T.alloc_var(T.int32)
            l_tie_start_pos = T.alloc_var(T.int32)
            l_selected_pos = T.alloc_var(T.int32)
            l_sort_lhs = T.alloc_var(T.int32)
            l_sort_rhs = T.alloc_var(T.int32)
            l_src_idx = T.alloc_var(T.int32)
            l_src_row = T.alloc_var(T.int32)
            l_split_id = T.alloc_var(T.int32)
            l_range_len = T.alloc_var(T.int32)
            l_base_start = T.alloc_var(T.int32)
            l_cluster_rank = T.alloc_var(T.int32)
            l_peer_rank = T.alloc_var(T.int32)
            l_peer_offset = T.alloc_var(T.int32)
            l_candidate_idx = T.alloc_var(T.int32)

            pos = T.alloc_var(T.int32)

            l_new_topk = topk
            l_src_row = bx // tbc_blocks
            l_split_id = bx - l_src_row * tbc_blocks
            l_base_start = starts[l_src_row]
            l_range_len = ends[l_src_row] - l_base_start
            l_start_idx = l_base_start + (l_range_len * l_split_id) // tbc_blocks
            l_end_idx = l_base_start + (l_range_len * (l_split_id + 1)) // tbc_blocks

            for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                l_candidate_idx = s * BLOCK_SIZE + tx
                if l_candidate_idx < topk:
                    s_partial_idx[l_candidate_idx] = T.cast(-1, T.int32)
            T.sync_threads()

            # Stage 1: local top-k on each shard (one CTA per shard).
            T.fill(s_histogram, 0)
            T.fill(s_num_input[0], 0)

            T.sync_threads()
            for s in T.serial(T.ceildiv(l_end_idx - l_start_idx, BLOCK_SIZE)):
                input_idx = l_start_idx + s * BLOCK_SIZE + tx
                l_src_idx = T.cast(-1, T.int32)
                if input_idx < l_end_idx and input_idx < seq_len:
                    l_src_idx = input_idx

                if l_src_idx >= 0 and l_src_idx < seq_len:
                    inval_int16 = convert_to_uint16(input[l_src_row, l_src_idx])
                    T.atomic_add(s_histogram[inval_int16], 1)
            T.sync_threads()

            # cumsum
            if tx < RADIX:
                for i in T.serial(8):
                    offset = 1 << i
                    T.sync_threads(3, RADIX)
                    if tx < RADIX - offset:
                        l_val = s_histogram[tx] + s_histogram[tx + offset]
                    T.sync_threads(3, RADIX)
                    if tx < RADIX - offset:
                        s_histogram[tx] = l_val

                # find threshold bin id
                T.sync_threads(3, RADIX)
                if s_histogram[tx] > l_new_topk and s_histogram[tx + 1] <= l_new_topk:
                    s_threshold_bin_id[0] = tx
            T.sync_threads()
            l_threshold_bin_id = s_threshold_bin_id[0]
            l_new_topk = l_new_topk - s_histogram[l_threshold_bin_id + 1]
            T.sync_threads()

            # Collect all elements with exponent >= threshold.
            for s in T.serial(T.ceildiv(l_end_idx - l_start_idx, BLOCK_SIZE)):
                T.sync_threads()
                input_idx = l_start_idx + s * BLOCK_SIZE + tx
                l_src_idx = T.cast(-1, T.int32)
                if input_idx < l_end_idx and input_idx < seq_len:
                    l_src_idx = input_idx

                if l_src_idx >= 0 and l_src_idx < seq_len:
                    bin_id = convert_to_uint16(input[l_src_row, l_src_idx])
                    l_bin_id32 = T.cast(bin_id, T.int32)
                    if l_bin_id32 > l_threshold_bin_id:
                        # need a pos = T.atomic_add(s_histogram[bin_id32+1], 1)
                        pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True)
                        s_partial_idx[pos] = l_src_idx

                    elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                        # pos = s_num_input[0]
                        pos = T.atomic_add(s_num_input[0], 1, return_prev=True)
                        s_input_idx[0, pos] = l_src_idx

            # Stage 2: local tail pass.
            for round in T.serial(4):
                if l_new_topk <= 0:
                    break

                r_idx = round % 2
                l_start_pos = topk - l_new_topk

                T.sync_threads()
                T.fill(s_histogram, 0)
                if tx == 0:
                    s_num_input[r_idx ^ 1] = 0
                T.sync_threads()

                l_num_input = s_num_input[r_idx]
                for s in T.serial(T.ceildiv(l_num_input, BLOCK_SIZE)):
                    if s * BLOCK_SIZE + tx < l_num_input:
                        l_bin_id32 = T.cast(
                            ((convert_to_uint32(input[l_src_row, s_input_idx[r_idx, s * BLOCK_SIZE + tx]]) >> (24 - round * 8)) & 0xFF),
                            T.int32,
                        )
                        T.atomic_add(s_histogram[l_bin_id32], 1)
                T.sync_threads()
                # cumsum
                if tx < RADIX:
                    for i in T.serial(8):
                        offset = 1 << i
                        T.sync_threads(3, RADIX)
                        if tx < RADIX - offset:
                            l_val = s_histogram[tx] + s_histogram[tx + offset]
                        T.sync_threads(3, RADIX)
                        if tx < RADIX - offset:
                            s_histogram[tx] = l_val

                    # find threshold bin id
                    T.sync_threads(3, RADIX)
                    if s_histogram[tx] > l_new_topk and s_histogram[tx + 1] <= l_new_topk:
                        s_threshold_bin_id[0] = tx
                T.sync_threads()

                l_threshold_bin_id = s_threshold_bin_id[0]
                l_new_topk = l_new_topk - s_histogram[l_threshold_bin_id + 1]
                T.sync_threads()

                for s in T.serial(T.ceildiv(l_num_input, BLOCK_SIZE)):
                    T.sync_threads()
                    if s * BLOCK_SIZE + tx < l_num_input:
                        l_bin_id32 = T.cast(
                            ((convert_to_uint32(input[l_src_row, s_input_idx[r_idx, s * BLOCK_SIZE + tx]]) >> (24 - round * 8)) & 0xFF),
                            T.int32,
                        )
                        if l_bin_id32 > l_threshold_bin_id:
                            pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                            s_partial_idx[pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                        elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                            if round == 3:
                                if local_deterministic_sort:
                                    pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                                    if pos < SMEM_INPUT_SIZE:
                                        s_input_idx[r_idx ^ 1, pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                                else:
                                    l_out_pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                                    if l_out_pos < topk:
                                        s_partial_idx[l_out_pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]
                            else:
                                pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                                s_input_idx[r_idx ^ 1, pos] = s_input_idx[r_idx, s * BLOCK_SIZE + tx]

                if round == 3 and local_deterministic_sort and l_new_topk > 0:
                    T.sync_threads()
                    l_num_ties = s_num_input[r_idx ^ 1]

                    # Fill tail with sentinels so sorting always has deterministic input.
                    for s in T.serial(T.ceildiv(SMEM_INPUT_SIZE, BLOCK_SIZE)):
                        tie_idx = s * BLOCK_SIZE + tx
                        if tie_idx < SMEM_INPUT_SIZE and tie_idx >= l_num_ties:
                            s_input_idx[r_idx ^ 1, tie_idx] = T.cast(0x7FFFFFFF, T.int32)
                    T.sync_threads()

                    # Sort tie candidates by original index ascending.
                    for i1 in T.serial(BITONIC_SORT_ITERS):
                        for i2 in T.serial(i1 + 1):
                            gap = 1 << (i1 - i2)
                            direction_mask = 1 << (i1 + 1)
                            for s in T.serial(T.ceildiv(SMEM_INPUT_SIZE, BLOCK_SIZE)):
                                tie_idx = s * BLOCK_SIZE + tx
                                other_idx = tie_idx ^ gap
                                if tie_idx < SMEM_INPUT_SIZE and other_idx < SMEM_INPUT_SIZE and tie_idx < other_idx:
                                    l_sort_lhs = s_input_idx[r_idx ^ 1, tie_idx]
                                    l_sort_rhs = s_input_idx[r_idx ^ 1, other_idx]
                                    if (tie_idx & direction_mask) == 0:
                                        if l_sort_lhs > l_sort_rhs:
                                            s_input_idx[r_idx ^ 1, tie_idx] = l_sort_rhs
                                            s_input_idx[r_idx ^ 1, other_idx] = l_sort_lhs
                                    else:
                                        if l_sort_lhs < l_sort_rhs:
                                            s_input_idx[r_idx ^ 1, tie_idx] = l_sort_rhs
                                            s_input_idx[r_idx ^ 1, other_idx] = l_sort_lhs
                            T.sync_threads()

                    l_tie_start_pos = l_start_pos + s_histogram[l_threshold_bin_id + 1]
                    for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                        tie_idx = s * BLOCK_SIZE + tx
                        if tie_idx < l_new_topk and tie_idx < l_num_ties:
                            if tie_break == TIE_BREAK_SMALL:
                                l_selected_pos = tie_idx
                            else:
                                l_selected_pos = l_num_ties - 1 - tie_idx
                            l_out_pos = l_tie_start_pos + tie_idx
                            if l_out_pos < topk and l_selected_pos >= 0 and l_selected_pos < l_num_ties:
                                s_partial_idx[l_out_pos] = s_input_idx[r_idx ^ 1, l_selected_pos]

            if True:
                # Precompute 32-bit sortable keys for local partial candidates.
                for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                    l_candidate_idx = s * BLOCK_SIZE + tx
                    if l_candidate_idx < topk:
                        l_src_idx = s_partial_idx[l_candidate_idx]
                        if l_src_idx >= 0 and l_src_idx < seq_len:
                            s_partial_key32[l_candidate_idx] = convert_to_uint32(input[l_src_row, l_src_idx])
                        else:
                            s_partial_key32[l_candidate_idx] = T.cast(0, T.uint32)
                T.sync_threads()

            if tbc_blocks == 1:
                # Fast path: no inter-CTA reduction needed.
                for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                    l_candidate_idx = s * BLOCK_SIZE + tx
                    if l_candidate_idx < topk:
                        index[l_src_row, l_candidate_idx] = T.cast(s_partial_idx[l_candidate_idx], out_dtype)
            else:
                # Hierarchical in-cluster tree reduction.
                T.cluster_sync()
                l_cluster_rank = T.block_rank_in_cluster()

                # Unrolled tree levels avoid dynamic while-loop lowering issues.
                for reduce_level in range(6):
                    reduce_stride = 1 << reduce_level
                    if reduce_stride >= tbc_blocks:
                        break
                    if (l_cluster_rank % (2 * reduce_stride)) == 0:
                        l_peer_rank = l_cluster_rank + reduce_stride
                        if l_peer_rank < tbc_blocks:
                            _hierarchical_reduce_pair(
                                l_peer_rank,
                                input,
                                l_src_row,
                                seq_len,
                                topk,
                                BLOCK_SIZE,
                                REDUCE_CANDIDATE_LEN,
                                RADIX,
                                SMEM_INPUT_SIZE,
                                BITONIC_SORT_ITERS,
                                tie_break,
                                deterministic_enabled,
                                tx,
                                s_summary_idx,
                                s_partial_idx,
                                s_partial_key32,
                                s_histogram,
                                s_num_input,
                                s_threshold_bin_id,
                                s_input_idx,
                                s_summary_stage2_key,
                            )
                    T.cluster_sync()

                if l_cluster_rank == 0:
                    for s in T.serial(T.ceildiv(topk, BLOCK_SIZE)):
                        l_candidate_idx = s * BLOCK_SIZE + tx
                        if l_candidate_idx < topk:
                            index[l_src_row, l_candidate_idx] = T.cast(s_partial_idx[l_candidate_idx], out_dtype)

                # Keep all CTAs in the cluster alive until hierarchical summary finishes.
                T.cluster_sync()

    return tl_topk_kernel


def _topk_reference_with_tie_break(input, topk, tie_break_mode):
    if tie_break_mode == TIE_BREAK_SMALL:
        return torch.argsort(input, dim=-1, descending=True, stable=True)[:, :topk]
    if tie_break_mode == TIE_BREAK_LARGE:
        seq_len = input.shape[-1]
        reversed_input = torch.flip(input, dims=[-1])
        reversed_idx = torch.argsort(reversed_input, dim=-1, descending=True, stable=True)[:, :topk]
        return (seq_len - 1 - reversed_idx).to(torch.int64)
    raise ValueError(f"Unsupported tie_break mode: {tie_break_mode}")


def tl_topk(input, starts, ends, topk, tie_break="none"):
    batch, _ = input.shape
    tie_break_mode = _normalize_tie_break(tie_break)
    tbc_blocks = _select_tbc_blocks(starts, ends, topk)
    kernel = tl_topk_impl(topk, tie_break=tie_break_mode, tbc_blocks=tbc_blocks)
    output = torch.zeros(batch, topk, dtype=torch.int32, device=input.device)
    kernel(input, output, starts, ends)
    return output.to(torch.int32)


def test_topk_selector(batch=16, seq_len=512 * 1024, topk=2048, tie_break="none"):
    torch.manual_seed(1)
    input = torch.randn(batch, seq_len, dtype=torch.float32).cuda()
    starts = torch.zeros(batch, dtype=torch.int32).cuda()
    ends = torch.ones(batch, dtype=torch.int32).cuda() * seq_len
    tie_break_mode = _normalize_tie_break(tie_break)

    indexes = tl_topk(input, starts, ends, topk, tie_break=tie_break_mode)
    print(indexes)

    if tie_break_mode == TIE_BREAK_NONE:
        indexes_ref = torch.topk(input, topk, dim=-1)[1]
    else:
        indexes_ref = _topk_reference_with_tie_break(input, topk, tie_break_mode)
    print(indexes_ref)

    # indexes_ref = fast_topk(input, topk)
    # print(indexes_ref)

    # Calculate intersection of out_ref and out_trt
    for i in range(batch):
        ref_np = indexes_ref[i].cpu().to(torch.int32).numpy()
        trt_np = indexes[i].cpu().to(torch.int32).numpy()

        set_ref = set(ref_np)
        set_trt = set(trt_np)
        intersection = set_ref & set_trt
        print("selected/all:", len(intersection), "/", len(set_ref), "=", len(intersection) / len(set_ref))

    # Performance test with CUDA events

    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # Warmup
    for _ in range(5):
        _ = tl_topk(input, starts, ends, topk, tie_break=tie_break_mode)
    torch.cuda.synchronize()

    n_iters = 20
    start_event.record()
    for _ in range(n_iters):
        _ = tl_topk(input, starts, ends, topk, tie_break=tie_break_mode)
    end_event.record()
    torch.cuda.synchronize()
    elapsed_time_ms = start_event.elapsed_time(end_event)
    print(f"Average tl_topk time: {elapsed_time_ms / n_iters:.3f} ms")

    # Torch topk time
    start_event.record()
    for _ in range(n_iters):
        _ = torch.topk(input, topk, dim=-1)[1]
    end_event.record()
    torch.cuda.synchronize()
    elapsed_time_ms = start_event.elapsed_time(end_event)
    print(f"Average torch.topk time: {elapsed_time_ms / n_iters:.3f} ms")


def run_regression_perf(
    batch=16,
    seq_len=512 * 1024,
    topk=2048,
    tie_break="none",
    backend="cupti",
):
    torch.manual_seed(1)
    input = torch.randn(batch, seq_len, dtype=torch.float32).cuda()
    starts = torch.zeros(batch, dtype=torch.int32).cuda()
    ends = torch.ones(batch, dtype=torch.int32).cuda() * seq_len
    tie_break_mode = _normalize_tie_break(tie_break)
    tbc_blocks = _select_tbc_blocks(starts, ends, topk)

    from tilelang.profiler import do_bench

    kernel = tl_topk_impl(
        topk,
        tie_break=tie_break_mode,
        tbc_blocks=tbc_blocks,
    )
    output = torch.zeros(batch, topk, dtype=torch.int32, device=input.device)

    def run_kernel_only():
        kernel(input, output, starts, ends)

    return do_bench(run_kernel_only, backend=backend)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512 * 1024)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--tie-break", choices=["none", "small", "large"], default="none")
    args = parser.parse_args()

    test_topk_selector(
        batch=args.batch,
        seq_len=args.seq_len,
        topk=args.topk,
        tie_break=args.tie_break,
    )
