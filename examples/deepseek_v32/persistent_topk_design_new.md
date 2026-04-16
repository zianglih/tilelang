```python
# we launch a fixed number of concurrent blocks, each with unique `cta_idx`
# we guarantee `n_cta <= max resident CTAs`
n_cta = 64 * 2
min_chunk_size = 32 * 1024

# host pre-inits per-row barrier states before launch:
# barrier_phase[b] = 0, barrier_arrived[b] = 0, barrier_expected[b] = n_split_0
def row_barrier_arrive_and_wait(
    row,
    expected_next,
    barrier_phase,
    barrier_arrived,
    barrier_expected,
):
    # Sense-reversing per-row barrier:
    # - phase: generation id
    # - arrived: arrivals in current generation
    # - expected: participant CTA count in current generation
    my_phase = atomic_load(barrier_phase[row], memory_order="acquire")

    # Publish this CTA's global writes before announcing arrival.
    threadfence_device()

    old = atomic_add(barrier_arrived[row], 1, memory_order="acq_rel", return_prev=True)
    expected = atomic_load(barrier_expected[row], memory_order="acquire")

    if old + 1 == expected:
        # Last arriver updates next generation and releases phase.
        atomic_store(barrier_arrived[row], 0, memory_order="relaxed")
        atomic_store(barrier_expected[row], expected_next, memory_order="relaxed")
        atomic_add(barrier_phase[row], 1, memory_order="release")
    else:
        # Wait for phase advance (acquire).
        while atomic_load(barrier_phase[row], memory_order="acquire") == my_phase:
            pass


def topk(b, t0, k, barrier_phase, barrier_arrived, barrier_expected):
    # Outermost wave loop
    n_wave = ceil_div(b, n_cta)
    if n_wave > 1:
        # Standard persistent no split topk
        ...
    else:
        # Preparation: refit `cta_idx` to `cta_b_idx` and `cta_split_idx`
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
            if n_split == 1:
                # Partial topk
                ...
                # Write back result
                ...
                return
            else:
                # Partial topk
                ...

                t_next = n_split * k
                max_split = ceil_div(t_next, min_chunk_size)
                n_split_next = min(n_split, max_split)

                # One thread per CTA performs cross-CTA barrier.
                if tx == 0:
                    row_barrier_arrive_and_wait(
                        cta_b_idx,
                        expected_next=n_split_next,
                        barrier_phase=barrier_phase,
                        barrier_arrived=barrier_arrived,
                        barrier_expected=barrier_expected,
                    )
                sync_threads()

                t = t_next
                n_split = n_split_next
                if cta_split_idx >= n_split:
                    # Discard blocks in this `cta_b_idx` group that no longer has future work
                    return

```
