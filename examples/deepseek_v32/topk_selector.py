import torch
import tilelang
import tilelang.language as T

pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

TIE_BREAK_NONE = 0
TIE_BREAK_SMALL = 1
TIE_BREAK_LARGE = 2
_KERNEL_CACHE = {}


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


@tilelang.jit(pass_configs=pass_configs)
def tl_topk_impl(topk, in_dtype=T.float32, out_dtype=T.int32, tie_break=TIE_BREAK_NONE):
    tie_break = _normalize_tie_break(tie_break)
    deterministic_enabled = tie_break != TIE_BREAK_NONE
    batch = T.dynamic("batch")
    seq_len = T.dynamic("seq_len")
    RADIX = 1 << 8
    BLOCK_SIZE = 1024

    @T.prim_func
    def tl_topk_kernel(
        input: T.Tensor[(batch, seq_len), in_dtype],
        index: T.Tensor[(batch, topk), out_dtype],
        starts: T.Tensor[(batch), out_dtype],
        ends: T.Tensor[(batch), out_dtype],
        scratch_idx: T.Tensor[(2, batch, seq_len), out_dtype],
    ):
        with T.Kernel(batch, threads=BLOCK_SIZE) as (bx):
            tx = T.get_thread_binding()

            s_threshold_bin_id = T.alloc_shared([1], T.int32)
            s_histogram = T.alloc_shared([RADIX + 1], T.int32)
            s_num_input = T.alloc_shared([2], T.int32)

            l_threshold_bin_id = T.alloc_var(T.int32)
            l_new_topk = T.alloc_var(T.int32)
            l_num_input = T.alloc_var(T.int32)
            l_bin_id32 = T.alloc_var(T.int32)
            l_val = T.alloc_var(T.int32)
            l_start_pos = T.alloc_var(T.int32)
            l_start_idx = T.alloc_var(T.int32)
            l_end_idx = T.alloc_var(T.int32)
            l_out_pos = T.alloc_var(T.int32)
            l_num_ties = T.alloc_var(T.int32)
            l_tie_base = T.alloc_var(T.int32)
            l_best_idx = T.alloc_var(T.int32)
            l_best_pos = T.alloc_var(T.int32)
            l_cand_idx = T.alloc_var(T.int32)

            pos = T.alloc_var(T.int32)

            l_new_topk = topk
            l_start_idx = starts[bx]
            l_end_idx = ends[bx]

            # stage 1: use 8bit to do quick topk
            T.fill(s_histogram, 0)
            T.fill(s_num_input[0], 0)

            T.sync_threads()
            for s in T.serial(T.ceildiv(seq_len, BLOCK_SIZE)):
                input_idx = s * BLOCK_SIZE + tx
                if input_idx < l_end_idx and input_idx >= l_start_idx and input_idx < seq_len:
                    inval_int16 = convert_to_uint16(input[bx, input_idx])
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

            # collect all elements with exponent ≥ threshold
            for s in T.serial(T.ceildiv(seq_len, BLOCK_SIZE)):
                T.sync_threads()
                input_idx = s * BLOCK_SIZE + tx
                if input_idx < l_end_idx and input_idx >= l_start_idx and input_idx < seq_len:
                    bin_id = convert_to_uint16(input[bx, input_idx])
                    l_bin_id32 = T.cast(bin_id, T.int32)
                    if l_bin_id32 > l_threshold_bin_id:
                        # need a pos = T.atomic_add(s_histogram[bin_id32+1], 1)
                        pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True)
                        index[bx, pos] = input_idx

                    elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                        # pos = s_num_input[0]
                        pos = T.atomic_add(s_num_input[0], 1, return_prev=True)
                        if pos < seq_len:
                            scratch_idx[0, bx, pos] = input_idx

            # stage 2: tail pass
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
                            ((convert_to_uint32(input[bx, scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]]) >> (24 - round * 8)) & 0xFF),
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
                            ((convert_to_uint32(input[bx, scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]]) >> (24 - round * 8)) & 0xFF),
                            T.int32,
                        )
                        if l_bin_id32 > l_threshold_bin_id:
                            pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                            index[bx, pos] = scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]
                        elif l_bin_id32 == l_threshold_bin_id and l_new_topk > 0:
                            if round == 3:
                                if deterministic_enabled:
                                    pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                                    if pos < seq_len:
                                        scratch_idx[r_idx ^ 1, bx, pos] = scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]
                                else:
                                    l_out_pos = T.atomic_add(s_histogram[l_bin_id32 + 1], 1, return_prev=True) + l_start_pos
                                    if l_out_pos < topk:
                                        index[bx, l_out_pos] = scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]
                            else:
                                pos = T.atomic_add(s_num_input[r_idx ^ 1], 1, return_prev=True)
                                if pos < seq_len:
                                    scratch_idx[r_idx ^ 1, bx, pos] = scratch_idx[r_idx, bx, s * BLOCK_SIZE + tx]

                if round == 3 and deterministic_enabled and l_new_topk > 0:
                    T.sync_threads()
                    if tx == 0:
                        l_num_ties = s_num_input[r_idx ^ 1]
                        l_tie_base = topk - l_new_topk
                        for out_i in T.serial(l_new_topk):
                            if tie_break == TIE_BREAK_SMALL:
                                l_best_idx = T.cast(0x7FFFFFFF, T.int32)
                            else:
                                l_best_idx = T.cast(-1, T.int32)
                            l_best_pos = T.cast(-1, T.int32)

                            for tie_i in T.serial(l_num_ties):
                                l_cand_idx = scratch_idx[r_idx ^ 1, bx, tie_i]
                                if l_cand_idx >= 0:
                                    if tie_break == TIE_BREAK_SMALL:
                                        if l_cand_idx < l_best_idx:
                                            l_best_idx = l_cand_idx
                                            l_best_pos = tie_i
                                    else:
                                        if l_cand_idx > l_best_idx:
                                            l_best_idx = l_cand_idx
                                            l_best_pos = tie_i

                            l_out_pos = l_tie_base + out_i
                            if l_best_pos >= 0 and l_out_pos < topk:
                                index[bx, l_out_pos] = l_best_idx
                                scratch_idx[r_idx ^ 1, bx, l_best_pos] = T.cast(-1, T.int32)
                    T.sync_threads()

    return tl_topk_kernel


def tl_topk(input, starts, ends, topk, tie_break="none"):
    batch, seq_len = input.shape
    indexes = torch.empty(batch, topk, dtype=torch.int32, device=input.device)
    scratch_idx = torch.empty(2, batch, seq_len, dtype=torch.int32, device=input.device)
    kernel = build_tl_topk_kernel(topk, tie_break=tie_break)
    kernel(input, indexes, starts, ends, scratch_idx)
    return indexes


def build_tl_topk_kernel(topk, tie_break="none"):
    tie_break_mode = _normalize_tie_break(tie_break)
    cache_key = (int(topk), int(tie_break_mode))
    if cache_key not in _KERNEL_CACHE:
        _KERNEL_CACHE[cache_key] = tl_topk_impl(topk, tie_break=tie_break_mode)
    return _KERNEL_CACHE[cache_key]


def tl_topk_into(input, starts, ends, output, scratch_idx, topk, tie_break="none", kernel=None):
    if kernel is None:
        kernel = build_tl_topk_kernel(topk, tie_break=tie_break)
    kernel(input, output, starts, ends, scratch_idx)
    return output


def _build_test_ranges(batch, seq_len, topk, device):
    starts = torch.zeros(batch, dtype=torch.int32, device=device)
    ends = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    if seq_len <= topk + 256:
        return starts, ends

    for row in range(batch):
        start = (row * 17) % 64
        end = seq_len - ((row * 13) % 64)
        if end - start <= topk:
            start = 0
            end = seq_len
        starts[row] = start
        ends[row] = end
    return starts, ends


def _expected_topk_sets_for_row(values_row, start, end, topk, tie_break):
    window = values_row[start:end]
    topk_vals, _ = torch.topk(window, topk, dim=0)
    kth_val = topk_vals[-1]
    abs_idx = torch.arange(start, end, dtype=torch.int64)
    gt_idx = abs_idx[window > kth_val]
    eq_idx = abs_idx[window == kth_val]
    needed = topk - int(gt_idx.numel())

    assert needed >= 0
    assert needed <= int(eq_idx.numel())

    gt_set = set(gt_idx.tolist())
    eq_set = set(eq_idx.tolist())

    if tie_break == "none":
        return gt_set, eq_set, needed

    if tie_break == "small":
        chosen = torch.sort(eq_idx, descending=False).values[:needed]
    elif tie_break == "large":
        chosen = torch.sort(eq_idx, descending=True).values[:needed]
    else:
        raise ValueError(f"Unsupported tie_break mode: {tie_break}")

    expected_set = gt_set | set(chosen.tolist())
    return expected_set, eq_set, needed


def _validate_topk_output(input_tensor, output_idx, starts, ends, topk, tie_break):
    input_cpu = input_tensor.cpu()
    output_cpu = output_idx.cpu().to(torch.int64)
    starts_cpu = starts.cpu().to(torch.int64)
    ends_cpu = ends.cpu().to(torch.int64)

    for row in range(input_cpu.shape[0]):
        start = int(starts_cpu[row].item())
        end = int(ends_cpu[row].item())
        out_list = output_cpu[row].tolist()
        out_set = set(out_list)

        assert len(out_list) == topk, f"Row {row}: output length mismatch"
        assert len(out_set) == topk, f"Row {row}: output contains duplicate indices"
        assert all(start <= idx < end for idx in out_list), f"Row {row}: output index out of [start, end)"

        expected_set, eq_set, needed = _expected_topk_sets_for_row(input_cpu[row], start, end, topk, tie_break)
        if tie_break == "none":
            gt_set = expected_set
            assert gt_set.issubset(out_set), f"Row {row}: none mode missed strictly larger values"
            tie_picks = out_set - gt_set
            assert len(tie_picks) == needed, f"Row {row}: none mode tie pick count mismatch"
            assert tie_picks.issubset(eq_set), f"Row {row}: none mode picked non-threshold ties"
        else:
            assert out_set == expected_set, f"Row {row}: deterministic tie set mismatch for mode={tie_break}"


def _benchmark_mode(input_tensor, starts, ends, topk, tie_break, n_iters=20):
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for _ in range(5):
        _ = tl_topk(input_tensor, starts, ends, topk, tie_break=tie_break)
    torch.cuda.synchronize()

    start_event.record()
    for _ in range(n_iters):
        _ = tl_topk(input_tensor, starts, ends, topk, tie_break=tie_break)
    end_event.record()
    torch.cuda.synchronize()
    return start_event.elapsed_time(end_event) / n_iters


def test_topk_selector(batch=4, seq_len=8 * 1024, topk=2048, tie_break="none", run_perf=False):
    torch.manual_seed(1)
    input_tensor = torch.randn(batch, seq_len, dtype=torch.float32, device="cuda")
    starts, ends = _build_test_ranges(batch, seq_len, topk, input_tensor.device)

    indexes = tl_topk(input_tensor, starts, ends, topk, tie_break=tie_break)
    _validate_topk_output(input_tensor, indexes, starts, ends, topk, tie_break=tie_break)
    print(f"[PASS] test_topk_selector mode={tie_break} batch={batch} seq_len={seq_len} topk={topk}")

    if run_perf:
        tl_ms = _benchmark_mode(input_tensor, starts, ends, topk, tie_break=tie_break)
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(20):
            _ = torch.topk(input_tensor, topk, dim=-1)[1]
        end_event.record()
        torch.cuda.synchronize()
        torch_ms = start_event.elapsed_time(end_event) / 20
        print(f"Average tl_topk time (mode={tie_break}): {tl_ms:.3f} ms")
        print(f"Average torch.topk time: {torch_ms:.3f} ms")


def test_tie_break_modes(batch=4, seq_len=8 * 1024, topk=2048):
    for tie_mode in ("none", "small", "large"):
        test_topk_selector(batch=batch, seq_len=seq_len, topk=topk, tie_break=tie_mode, run_perf=False)

    # Targeted boundary-tie case where `small` and `large` must diverge.
    strict_high = max(1, topk // 2)
    tie_pool = topk + strict_high
    valid_len = strict_high + tie_pool + 64
    max_start = (batch - 1) * 64
    assert seq_len >= valid_len + max_start, "seq_len too small for targeted tie-break test"

    input_tensor = torch.full((batch, seq_len), -10.0, dtype=torch.float32, device="cuda")
    starts = torch.zeros(batch, dtype=torch.int32, device="cuda")
    ends = torch.zeros(batch, dtype=torch.int32, device="cuda")

    for row in range(batch):
        start = row * 64
        end = start + valid_len
        starts[row] = start
        ends[row] = end

        input_tensor[row, start:end] = 0.0
        input_tensor[row, start : start + strict_high] = 2.0
        input_tensor[row, start + strict_high : start + strict_high + tie_pool] = 1.0

    out_none = tl_topk(input_tensor, starts, ends, topk, tie_break="none")
    out_small = tl_topk(input_tensor, starts, ends, topk, tie_break="small")
    out_large = tl_topk(input_tensor, starts, ends, topk, tie_break="large")

    _validate_topk_output(input_tensor, out_none, starts, ends, topk, tie_break="none")
    _validate_topk_output(input_tensor, out_small, starts, ends, topk, tie_break="small")
    _validate_topk_output(input_tensor, out_large, starts, ends, topk, tie_break="large")

    for row in range(batch):
        small_set = set(out_small[row].cpu().to(torch.int64).tolist())
        large_set = set(out_large[row].cpu().to(torch.int64).tolist())
        assert small_set != large_set, f"Row {row}: expected small/large to choose different tie indices"

    print("[PASS] test_tie_break_modes boundary-tie case")


def run_regression_perf(batch=64, seq_len=32 * 1024, topk=2048, tie_break="none"):
    torch.manual_seed(1)
    input = torch.randn(batch, seq_len, dtype=torch.float32).cuda()
    starts = torch.zeros(batch, dtype=torch.int32).cuda()
    ends = torch.ones(batch, dtype=torch.int32).cuda() * seq_len
    output = torch.empty(batch, topk, dtype=torch.int32, device=input.device)
    scratch_idx = torch.empty(2, batch, seq_len, dtype=torch.int32, device=input.device)
    kernel = build_tl_topk_kernel(topk, tie_break=tie_break)

    from tilelang.profiler import do_bench

    def run_kernel_only():
        kernel(input, output, starts, ends, scratch_idx)

    return do_bench(run_kernel_only, backend="cupti")


if __name__ == "__main__":
    test_tie_break_modes()
