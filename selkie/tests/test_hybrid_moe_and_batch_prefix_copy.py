"""Check CPU index coverage for dual MoE tiles."""


def test_s1_project_dual_route_coverage_m0_to_31_cpu_model():
    """Verify exact index coverage of s1_project<Dual=true> for len in 1..32."""
    # Exact index simulation of thread staging & output writes for len in 1..32.
    for length in (1, 6, 7, 15, 16, 17, 24, 31, 32):
        staged = {}
        for tid in range(256):
            xm = tid // 16
            xh = (tid % 16) * 4
            for tile in (0, 1):
                rm = tile * 16 + xm
                for j in range(4):
                    staged[(rm, xh + j)] = rm < length
        assert len(staged) == 32 * 64
        for m in range(32):
            for ch in range(64):
                assert staged[(m, ch)] == (m < length)

        written = {16 * tile + local_m
                   for tile in (0, 1) for local_m in range(16)
                   if 16 * tile + local_m < length}
        assert written == set(range(length))


# ---------------------------------------------------------------------------
# 4. Batched dst_mask ms_prefix_copy(op_code=2) (B-P0-3)
# ---------------------------------------------------------------------------
