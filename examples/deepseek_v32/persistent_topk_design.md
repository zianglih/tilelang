We want to launch a fixed number N_CTA of blocks no matter the problem size [B, T].
The kernel takes in a double partial workspace buffer, for storing topk results for partial sequences.
For simplicity, we assume B is always smaller than N_CTA.
We pre define a minimum chunk size MIN_CHUNK_SIZE, like 32x1024
In each stage, each block roughly first do a workload mapping, and do a partial topk, untill the entire result is ready.

Workload mapping preparation:
For each block with CTA_IDX, we want to assign it a unique (CTA_B, CTA_SPLIT_IDX) from below:
First grab problem sequence length T0.
MAX_SPLIT_0 = ceil_div(T0, MIN_CHUNK_SIZE)
N_SPLIT_0 = min(floor_div(N_CTA, B), MAX_SPLIT_0), CHUNK_SIZE = ceil_div(T0, N_SPLIT_0)
N_ACTIVE_CTA = N_SPLIT_0 x B
CTA_B = CTA_IDX / N_SPLIT_0, CTA_SPLIT_IDX = CTA_IDX % N_SPLIT_0, for work mapping.

Workload mapping:
First grab current active sequence length T.
MAX_SPLIT = floor_div(T, MIN_CHUNK_SIZE)
We further calculate split factor by N_SPLIT = min(floor_div(N_CTA, B), MAX_SPLIT), CHUNK_SIZE = ceil_div(T, N_SPLIT)
N_ACTIVE_CTA = N_SPLIT x B, each block checks its CTA_IDX with N_ACTIVE_CTA, if bigger, it has no work to do and early exit.
Each block further derives CTA_B = CTA_IDX / N_ACTIVE_CTA, CTA_SPLIT = CTA_IDX % N_ACTIVE_CTA, for work mapping.
Now each block fully knows what work is assigned, it is CTA_B th sequence, slice [CTA_SPLIT x CHUNK_SIZE, min(T, (CTA_SPLIT + 1) x CHUNK_SIZE)] in that sequence.
Each block also knows where it should write its partial topk result of shape [1, K] to, it is CTA_B th row, and [CTA_SPLIT x k, (CTA_SPLIT + 1) x k].

Partial topk:
Each block computes its own partial topk results (with the passed in tie break mdoe) and write to the double buffer.
We ping pong between 2 buffers.
Update T after this iteration, T_new = N_SPLIT x k.
If N_SPLIT is 1, this means the full result is ready, proceed with wirting out.
If N_SPLIT is not 1, this means we still need to work on partial topk, loop back to workload mapping.

```python
# we launch a fixed number of concurrent blocks, each with unique `cta_idx`
n_cta = 64 * 2
min_chunk_size = 32 * 1024
def topk(b, t0, k, counter_buffer):
    # Outermost wave loop
    n_wave = ceil_div(n_cta, b)
    if n_wave == 1:
        # Standard persistent no split topk
        ...
    else:
        # Preparation: refit `cta_idx` to `cta_b` and `cta_split_idx`
        max_split_0 = ceil_div(t0, min_chunk_size)
        n_split_0 = min(floor_div(n_cta, b), max_split_0)
        n_active_cta = n_split_0 * b
        if cta_idx >= n_active_cta:
            # Discard non mapped blocks
            return
        cta_b_idx = floor_div(cta_idx, n_split_0)
        cta_split_idx = cta_idx % n_split_0

        n_split = n_split_0
        t = t0
        while True:
            chunk_size = ceil_div(t, n_split)
            # Partial topk
            ...
            if n_split == 1:
                # Write back result
                ...
            else:
                if cta_split_idx == 0:
                    # Leading block reset counter
                    counter_buffer[cta_b] = 0
                atomic_add(counter_buffer[cta_b], 1)
                while counter_buffer[cta_b] != n_split:
                    # Wait for other blocks with same `cta_b_idx`
                    pass
                t = n_split * k
                max_split = ceil_div(t, min_chunk_size)
                n_split = min(n_split, max_split)
                if cta_split_idx >= n_split:
                    # Discard blocks in this `cta_b_idx` group that no longer has future work
                    return

```
