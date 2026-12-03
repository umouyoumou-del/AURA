"""End-to-end verification for AURA v2.0.0 Flagship Unified Runtime."""
import sys
from pathlib import Path
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "python"))
from aura import Aura


def main():
    a = Aura()
    assert a.ctrl_version().endswith("-init.ae") and a.ctrl_version() >= "2.0.0-init.ae", f"Unexpected ctrl_version: {a.ctrl_version()}"
    a.ctrl_reset_stats()
    rng = np.random.default_rng(20)

    # 1. Native C-level init.ae auto-discovery (libaura.so -> libaura_ctrl.so direct C bridge!)
    ninfo = a.native_ctrl_info()
    assert ninfo["available"] and ninfo["version"].endswith("-init.ae"), f"Native C ctrl failed: {ninfo}"
    print(f"[1] Native C-Level init.ae Bridge: available={ninfo['available']}, version={ninfo['version']}")

    # 2. 64-Byte Cacheline-Aligned Arena Pool (1,000 zero-malloc reset cycles)
    arena = a.arena_create(max_seq_len=256, d_model=128, n_experts=4)
    try:
        p1 = a.arena_alloc_addr(arena, 100)
        p2 = a.arena_alloc_addr(arena, 250)
        assert (p1 % 64) == 0 and (p2 % 64) == 0 and (p2 - p1) == 128
        peak_first = a.arena_stats(arena)["peak_bytes"]
        for _ in range(1000):
            a.arena_reset(arena)
            q1 = a.arena_alloc_addr(arena, 100)
            assert q1 == p1  # Exact same base slab address reused with zero heap churn!
        assert a.arena_stats(arena)["peak_bytes"] == peak_first
        print(f"[2] 64B-Aligned Arena Pool: 1,000 zero-malloc cycles verified (base=0x{p1:x}, align=64B)")

        # 3. Zero-Copy mmap .safetensors Reader (F32, F16, and BF16 round-trip) + End-to-End 2-Layer MoE Transformer!
        st_path = REPO_DIR / "tests" / "_tmp_v20_moe_model.safetensors"
        try:
            D, H, H_kv, HD, I, E, K = 32, 4, 2, 8, 48, 4, 2
            tensors_to_save = {
                "tok_emb": (rng.standard_normal((64, D)).astype(np.float32) * 0.2, "F16"),
            }
            for lv in range(2):
                tensors_to_save[f"l{lv}.w_rms_attn"] = (np.ones(D, dtype=np.float32), "F32")
                tensors_to_save[f"l{lv}.w_q"] = (rng.standard_normal((H * HD, D)).astype(np.float32) * 0.15, "BF16")
                tensors_to_save[f"l{lv}.w_k"] = (rng.standard_normal((H_kv * HD, D)).astype(np.float32) * 0.15, "BF16")
                tensors_to_save[f"l{lv}.w_v"] = (rng.standard_normal((H_kv * HD, D)).astype(np.float32) * 0.15, "F16")
                tensors_to_save[f"l{lv}.w_o"] = (rng.standard_normal((D, H * HD)).astype(np.float32) * 0.15, "F32")
                tensors_to_save[f"l{lv}.w_rms_ffn"] = (np.ones(D, dtype=np.float32), "F32")
                tensors_to_save[f"l{lv}.router_w"] = (rng.standard_normal((E, D)).astype(np.float32) * 0.2, "F32")
                tensors_to_save[f"l{lv}.w_gate"] = (rng.standard_normal((E, I, D)).astype(np.float32) * 0.15, "F16")
                tensors_to_save[f"l{lv}.w_up"] = (rng.standard_normal((E, I, D)).astype(np.float32) * 0.15, "F16")
                tensors_to_save[f"l{lv}.w_down"] = (rng.standard_normal((E, D, I)).astype(np.float32) * 0.15, "BF16")

            Aura.save_safetensors(st_path, tensors_to_save, metadata={"format": "aura-v2.0", "arch": "moe-2L"})
            loaded = a.safetensors_load_all_f32(st_path, list(tensors_to_save.keys()))
            # Verify F32 exactness & F16/BF16 precision
            assert np.array_equal(loaded["l0.w_o"], tensors_to_save["l0.w_o"][0])
            assert np.max(np.abs(loaded["l0.w_q"] - tensors_to_save["l0.w_q"][0])) < 2e-3
            print(f"[3] Zero-Copy mmap SafeTensors: loaded {len(loaded)} F32/F16/BF16 tensors cleanly!")

            # 4. Byte-Level BPE Tokenizer (UTF-8 English + Chinese lossless round-trip)
            merges = [
                (ord("a"), ord("u"), 256),
                (256, ord("r"), 257),
                (257, ord("a"), 258),  # "aura" -> single token 258!
            ]
            sample_txt = "aura v2.0 统一运行时 aura!"
            tok_ids = a.bpe_encode(sample_txt, merges)
            assert 258 in tok_ids and len(tok_ids) < len(sample_txt.encode("utf-8"))
            dec_txt = a.bpe_decode(tok_ids, merges).decode("utf-8")
            assert dec_txt == sample_txt
            print(f"[4] BPE Tokenizer: '{sample_txt}' -> {len(tok_ids)} tokens (compressed 'aura'->258) -> exact UTF-8 round-trip!")

            # 5. End-to-End 2-Layer MoE-Transformer: Full Prefill (seq=6) vs Prefill(4) + Step-by-Step KV Decode(1+1)!
            layers = [
                {k.split(".", 1)[1]: loaded[f"l{lv}.{k.split('.', 1)[1]}"] for k in loaded if k.startswith(f"l{lv}.")}
                for lv in range(2)
            ]
            prompt_ids = tok_ids[:6] % 64
            x_seq = loaded["tok_emb"][prompt_ids]  # [6, D]
            max_seq = 32

            # Run A: Full 6-token prefill in one shot
            kc_full = [np.zeros((H_kv, max_seq, HD), dtype=np.float32) for _ in range(2)]
            vc_full = [np.zeros((H_kv, max_seq, HD), dtype=np.float32) for _ in range(2)]
            h_full = x_seq
            for lv in range(2):
                h_full = a.llm_layer_forward(arena, h_full, layers[lv], kc_full[lv], vc_full[lv], pos_offset=0, n_heads=H, n_kv_heads=H_kv, top_k=K)

            # Run B: 4-token prefill + two 1-token autoregressive KV-cache decode steps!
            kc_inc = [np.zeros((H_kv, max_seq, HD), dtype=np.float32) for _ in range(2)]
            vc_inc = [np.zeros((H_kv, max_seq, HD), dtype=np.float32) for _ in range(2)]
            h_p4 = x_seq[:4]
            for lv in range(2):
                h_p4 = a.llm_layer_forward(arena, h_p4, layers[lv], kc_inc[lv], vc_inc[lv], pos_offset=0, n_heads=H, n_kv_heads=H_kv, top_k=K)
            h_t4 = x_seq[4:5]
            for lv in range(2):
                h_t4 = a.llm_layer_forward(arena, h_t4, layers[lv], kc_inc[lv], vc_inc[lv], pos_offset=4, n_heads=H, n_kv_heads=H_kv, top_k=K)
            h_t5 = x_seq[5:6]
            for lv in range(2):
                h_t5 = a.llm_layer_forward(arena, h_t5, layers[lv], kc_inc[lv], vc_inc[lv], pos_offset=5, n_heads=H, n_kv_heads=H_kv, top_k=K)

            prefill_decode_diff = float(np.max(np.abs(h_full[5] - h_t5[0])))
            assert prefill_decode_diff < 1e-5, f"Prefill vs KV-Decode mismatch: {prefill_decode_diff}"
            print(f"[5] 2-Layer MoE-Transformer (.safetensors -> Arena): Prefill(6) vs Prefill(4)+Decode(1+1) max_diff={prefill_decode_diff:.2e}")
        finally:
            if st_path.exists():
                st_path.unlink()
    finally:
        a.arena_destroy(arena)

    # 6. Zero-SDK Dynamic CUDA Driver Probe & 3-Tier Heterogeneous Router
    gpu_info = a.gpu_probe_cuda()
    assert gpu_info["device_count"] >= 0
    dev_choice = a.ctrl_het_select_device(gpu_info["device_count"] > 0, False, 1e8, 32.0)
    assert dev_choice in (0, 1, 2)
    print(f"[6] Zero-SDK CUDA Driver Probe: devices={gpu_info['device_count']}, selected_tier={dev_choice}")

    # 7. Lock-Free Work-Stealing Thread Pool (unbalanced parallel workload)
    N_tasks = 128
    results = np.zeros(N_tasks, dtype=np.float64)
    def heavy_task(idx: int, _tid: int):
        # Deliberately unbalanced work (idx * 20 iterations) to exercise sibling work-stealing!
        s = 0.0
        for k in range(1, (idx % 17) * 20 + 10):
            s += math.sin(idx * 0.1 + k * 0.01) if False else (1.0 / (k + idx + 1.0))
        results[idx] = s
    mode = a.tp_parallel_map(N_tasks, heavy_task, n_threads=4, flops_per_task=5000.0)
    ref_res = np.array([sum(1.0 / (k + i + 1.0) for k in range(1, (i % 17) * 20 + 10)) for i in range(N_tasks)])
    assert mode == 1 and np.max(np.abs(results - ref_res)) < 1e-12
    print(f"[7] Lock-Free Work-Stealing Thread Pool (4 workers, 128 unbalanced tasks): exact match (mode={mode})")

    # 8. Multi-Rank Ring-AllReduce & MoE Expert Parallel (EP) All-to-All
    ranks_in = [rng.standard_normal(257).astype(np.float32) for _ in range(4)]
    ranks_sum = a.comm_ring_allreduce(ranks_in, op=0)
    expected_sum = sum(ranks_in)
    for r in range(4):
        assert np.max(np.abs(ranks_sum[r] - expected_sum)) < 1e-5
    ranks_avg = a.comm_ring_allreduce(ranks_in, op=1)
    assert np.max(np.abs(ranks_avg[0] - expected_sum / 4.0)) < 1e-5

    # 4-Rank MoE EP All-to-All + inverse All-to-All round-trip
    send_counts = np.array([[2, 1, 3, 0], [1, 4, 0, 2], [3, 0, 2, 1], [0, 2, 1, 3]], dtype=np.int32)
    send_bufs = [rng.standard_normal((int(send_counts[r].sum()), 16)).astype(np.float32) for r in range(4)]
    recv_counts, recv_bufs = a.comm_moe_alltoall(send_counts, send_bufs)
    assert np.array_equal(recv_counts, send_counts.T)
    # Reverse All-to-All brings every token back to its exact origin rank!
    back_counts, back_bufs = a.comm_moe_alltoall(recv_counts, recv_bufs)
    assert np.array_equal(back_counts, send_counts)
    for r in range(4):
        assert np.array_equal(back_bufs[r], send_bufs[r])
    print("[8] 4-Rank Ring-AllReduce (SUM/AVG) + MoE Expert All-to-All round-trip: 100% exact!")

    st_ctrl = a.ctrl_stats()
    for fn in ["rt_arena_mb", "rt_choose_executor", "comm_select_algo", "llm_kv_quant_mode", "het_select_device"]:
        assert st_ctrl.get(fn, 0) >= 1, f"Missing automatic init.ae v2.0 call: {fn}"
    print(f"ALL AURA v2.0.0 FLAGSHIP RUNTIME CHECKS PASSED! (init.ae calls: {st_ctrl})")


if __name__ == "__main__":
    main()
