# Dense state store audit

Only dense allocations change. Packed outer buffers retain zero initialization, including empty segments and initial-state copies. No kernel arithmetic, tile sizes, gates, dtypes, launch options or public signatures change.

Forward: grid covers ceil(K/BK) x ceil(V/BV) x (N*H). Each valid (K,V) element belongs to exactly one tile. The loop visits NT=ceil(T/BT) steps; at every i_t % (BS/BT)==0 it stores the whole valid state tile to i_s=i_t//(BS/BT). This covers NS=ceil(T/BS), including a tail. Final-state storage covers the same tile after the loop, including NT=0, from the initialized FP32 local state or the initial state.

Backward: grid covers ceil(K/BK) x ceil(V/BV) x (N*HQ). The reverse loop visits the same state boundaries, writing each valid dh tile. The final local accumulator, initialized from dht or zero, is written to each valid dh0 element when h0 exists, including NT=0.

K/V masks cover real tensor dimensions; the returned tensors do not expose padded tile lanes. Tensor layouts, output buffers, state counts and split_size boundary semantics are preserved. The three additive zero-length tests pass on original production source and remain frozen for the candidate. Original eight state tests, official tolerances and tests/conftest.py poisoning remain unchanged.

This audit is a reason to test the optimization, not a substitute for actual NPU correctness and performance results.
