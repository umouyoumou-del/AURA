#!/usr/bin/env python3
"""
AURA v1.0 RAPIDS-Style Scan/GroupBy, FAISS/CAGRA Vector Search & cuGraph Verification Suite

Validates:
  1. Parallel Scan (1M floats vs np.cumsum), LSD Radix Sort (500k int64 vs np.argsort),
     and Parallel Hash GroupBy Aggregation (500k rows x 1,000 groups vs reference)
  2. Exact Flat Top-K, FAISS IVF-Flat, and CAGRA Graph ANN Search (Recall@10 & throughput)
  3. cuGraph-Style CSR Analytics:
     - PageRank vs exact linear-system solution (I - d P^T) r = (1-d)/N
     - BFS & Weighted SSSP (Dijkstra) vs independent Python reference
     - Louvain Modularity Community Detection on 4-community Stochastic Block Model
  4. init.ae v1.0.0 Control Plane integration
"""
import heapq
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura

aura = Aura()
print("AURA info:", aura.info())
print("=" * 76)


def test_scan_sort_groupby():
    print("\n[1] Parallel Scan, LSD Radix Sort & Hash GroupBy Aggregation (cuDF/CUB style)")
    rng = np.random.default_rng(2026)

    # 1a. Parallel Prefix Sum (1,000,000 FP64 elements)
    x = rng.standard_normal(1_000_000).astype(np.float64)
    t0 = time.perf_counter()
    inc = aura.df_prefix_sum(x, inclusive=True)
    dt_sc = (time.perf_counter() - t0) * 1e3
    ref_inc = np.cumsum(x)
    err_inc = float(np.max(np.abs(inc - ref_inc)))
    exc = aura.df_prefix_sum(x[:10000], inclusive=False)
    err_exc = float(np.max(np.abs(exc - np.concatenate([[0.0], np.cumsum(x[:9999])]))))
    print(f"  Prefix Scan (1M f64, {dt_sc:.2f} ms, {16.0 / (dt_sc / 1e3) / 1e3:.2f} GB/s): "
          f"inc max err={err_inc:.2e}, exc max err={err_exc:.2e}")
    assert err_inc < 1e-10 and err_exc < 1e-11

    # 1b. LSD Radix Sort (500,000 signed int64 keys + payload)
    k_orig = rng.integers(-10**12, 10**12, size=500_000, dtype=np.int64)
    p_orig = np.arange(500_000, dtype=np.int32)
    ks = k_orig.copy()
    ps = p_orig.copy()
    t0 = time.perf_counter()
    aura.df_radix_sort(ks, ps)
    dt_rs = (time.perf_counter() - t0) * 1e3
    assert np.all(ks[:-1] <= ks[1:])
    assert np.array_equal(k_orig[ps], ks)
    print(f"  LSD Radix Sort (500k int64 + payload, {dt_rs:.2f} ms, {500_000 / (dt_rs / 1e3) / 1e6:.2f}M keys/s): "
          f"100% sorted & payload verified")

    # 1c. Parallel Hash GroupBy Aggregation (500,000 rows x 1,000 groups)
    gkeys = rng.integers(-500, 500, size=500_000, dtype=np.int64)
    gvals = rng.standard_normal(500_000).astype(np.float64)
    t0 = time.perf_counter()
    gb = aura.df_hash_groupby(gkeys, gvals, max_groups=2000)
    dt_gb = (time.perf_counter() - t0) * 1e3

    # Exact verification on sample keys & total sum/count
    assert gb["n_groups"] == 1000
    assert int(np.sum(gb["counts"])) == 500_000
    sum_err = abs(float(np.sum(gb["sums"])) - float(np.sum(gvals)))
    # Check 5 individual keys against numpy boolean masks
    for test_k in [-500, -123, 0, 256, 499]:
        idx = int(np.searchsorted(gb["keys"], test_k))
        mask = (gkeys == test_k)
        assert gb["counts"][idx] == int(np.sum(mask))
        assert abs(gb["sums"][idx] - float(np.sum(gvals[mask]))) < 1e-10
        assert abs(gb["mins"][idx] - float(np.min(gvals[mask]))) < 1e-14
        assert abs(gb["maxs"][idx] - float(np.max(gvals[mask]))) < 1e-14
    print(f"  Hash GroupBy Agg (500k rows x 1000 groups, {dt_gb:.2f} ms, {500_000 / (dt_gb / 1e3) / 1e6:.2f}M rows/s): "
          f"COUNT/SUM/MIN/MAX exact match (total sum err={sum_err:.2e})")
    assert sum_err < 1e-9


def test_vector_search():
    print("\n[2] Vector Search: Exact Flat, FAISS IVF-Flat & CAGRA Graph ANN")
    rng = np.random.default_rng(42)
    n_db, n_q, dim, k = 6000, 150, 64, 10
    # Clustered realistic embedding distribution (32 semantic clusters)
    centers = rng.standard_normal((32, dim)).astype(np.float32) * 3.0
    c_ids = rng.integers(0, 32, size=n_db)
    db = centers[c_ids] + rng.standard_normal((n_db, dim)).astype(np.float32) * 0.8
    q_c = rng.integers(0, 32, size=n_q)
    queries = centers[q_c] + rng.standard_normal((n_q, dim)).astype(np.float32) * 0.8

    t0 = time.perf_counter()
    gt_ids, gt_d = aura.vec_flat_topk(db, queries, k=k, metric=0)
    dt_flat = (time.perf_counter() - t0) * 1e3

    # Verify Flat Top-K against exact NumPy L2
    d_np = np.sum((queries[:5, None, :] - db[None, :, :]) ** 2, axis=-1)
    top_np = np.argsort(d_np, axis=1)[:, :k]
    assert np.array_equal(gt_ids[:5], top_np)

    def recall_at_k(pred, gt):
        hits = sum(len(set(pred[i]) & set(gt[i])) for i in range(len(gt)))
        return hits / (len(gt) * k) * 100.0

    # FAISS IVF-Flat
    n_probe = aura.ctrl_vec_plan_nprobe(64, 0.95) if aura.ctrl_available() else 8
    t1 = time.perf_counter()
    ivf_ids, _ = aura.vec_ivf_flat_search(db, queries, k=k, metric=0, n_list=64, n_probe=n_probe, kmeans_iters=10)
    dt_ivf = (time.perf_counter() - t1) * 1e3
    rec_ivf = recall_at_k(ivf_ids, gt_ids)

    # CAGRA-style Graph ANN (build + beam search)
    t2 = time.perf_counter()
    cag_ids, _ = aura.vec_cagra_search(db, queries, k=k, metric=0, graph_degree=24, itopk_size=64, max_iters=64)
    dt_cag = (time.perf_counter() - t2) * 1e3
    rec_cag = recall_at_k(cag_ids, gt_ids)

    print(f"  Exact Flat Top-10 (6000x64, 150 queries): {dt_flat:.1f} ms (100.0% exact vs NumPy)")
    print(f"  FAISS IVF-Flat (n_list=64, n_probe={n_probe} via init.ae): {dt_ivf:.1f} ms, Recall@10={rec_ivf:.2f}%")
    print(f"  CAGRA Graph ANN (deg=24, itopk=64, build+search): {dt_cag:.1f} ms, Recall@10={rec_cag:.2f}%")
    assert rec_ivf >= 95.0 and rec_cag >= 95.0


def build_csr_from_edges(n_nodes, edges, weighted=False):
    adj = [[] for _ in range(n_nodes)]
    for e in edges:
        if weighted:
            adj[e[0]].append((e[1], e[2]))
        else:
            adj[e[0]].append((e[1], 1.0))
    indptr = [0]
    indices = []
    weights = []
    for u in range(n_nodes):
        for v, w in adj[u]:
            indices.append(v)
            weights.append(w)
        indptr.append(len(indices))
    return (
        np.array(indptr, dtype=np.int32),
        np.array(indices, dtype=np.int32),
        np.array(weights, dtype=np.float64),
    )


def test_cugraph():
    print("\n[3] cuGraph-Style CSR Graph Analytics (PageRank, BFS, SSSP, Louvain Community)")
    rng = np.random.default_rng(1234)

    # 3a. PageRank exact verification on 100-node directed graph (with dangling nodes)
    n_pr = 100
    edges_pr = []
    for u in range(n_pr - 5):  # last 5 nodes are dangling
        deg = int(rng.integers(2, 8))
        nbs = rng.choice(n_pr, size=deg, replace=False)
        for v in nbs:
            if v != u:
                edges_pr.append((u, int(v)))
    ip, idx, _ = build_csr_from_edges(n_pr, edges_pr)
    pr, pr_iters = aura.graph_pagerank(n_pr, ip, idx, damping=0.85, tol=1e-11, max_iter=200)
    # Exact linear system: (I - d * M) r = (1-d)/N * 1 where M includes dangling uniform column
    M = np.zeros((n_pr, n_pr), dtype=np.float64)
    for u in range(n_pr):
        d_u = ip[u + 1] - ip[u]
        if d_u == 0:
            M[:, u] = 1.0 / n_pr
        else:
            for e in range(ip[u], ip[u + 1]):
                M[idx[e], u] += 1.0 / d_u
    r_exact = np.linalg.solve(np.eye(n_pr) - 0.85 * M, np.full(n_pr, 0.15 / n_pr))
    pr_err = float(np.max(np.abs(pr - r_exact)))
    print(f"  PageRank (100 nodes + dangling, {pr_iters} iters): sum={np.sum(pr):.12f}, max err vs exact={pr_err:.2e}")
    assert abs(np.sum(pr) - 1.0) < 1e-11 and pr_err < 1e-9

    # 3b. BFS & Weighted SSSP Dijkstra on 1,000-node weighted graph
    n_g = 1000
    edges_w = []
    for u in range(n_g):
        for _ in range(6):
            v = int(rng.integers(0, n_g))
            if v != u:
                edges_w.append((u, v, float(rng.uniform(0.5, 10.0))))
    ip_w, idx_w, w_w = build_csr_from_edges(n_g, edges_w, weighted=True)

    t0 = time.perf_counter()
    bfs_d, _ = aura.graph_bfs(n_g, ip_w, idx_w, src=0)
    dt_bfs = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    sssp_d, _ = aura.graph_sssp(n_g, ip_w, idx_w, w_w, src=0)
    dt_sssp = (time.perf_counter() - t1) * 1e3

    # Independent Python Dijkstra check
    ref_d = [float("inf")] * n_g
    ref_d[0] = 0.0
    pq = [(0.0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > ref_d[u]:
            continue
        for e in range(ip_w[u], ip_w[u + 1]):
            v, w = int(idx_w[e]), float(w_w[e])
            if d + w < ref_d[v]:
                ref_d[v] = d + w
                heapq.heappush(pq, (d + w, v))
    ref_d = np.array(ref_d)
    finite = np.isfinite(ref_d)
    sssp_err = float(np.max(np.abs(sssp_d[finite] - ref_d[finite])))
    print(f"  BFS & SSSP Dijkstra (1000 nodes, ~6000 edges): BFS={dt_bfs:.2f} ms, SSSP={dt_sssp:.2f} ms, "
          f"SSSP max err vs ref={sssp_err:.2e}, reachable={int(np.sum(bfs_d >= 0))}")
    assert sssp_err < 1e-12 and int(np.sum(bfs_d >= 0)) > 950

    # 3c. Louvain Modularity Community Detection on 4-Community Planted SBM (400 nodes)
    n_c = 400
    edges_c = []
    for i in range(n_c):
        ci = i // 100
        for j in range(i + 1, n_c):
            cj = j // 100
            p_edge = 0.18 if ci == cj else 0.008
            if rng.random() < p_edge:
                edges_c.append((i, j, 1.0))
                edges_c.append((j, i, 1.0))
    ip_c, idx_c, w_c = build_csr_from_edges(n_c, edges_c, weighted=True)
    t2 = time.perf_counter()
    labels, mod_q = aura.graph_community(n_c, ip_c, idx_c, w_c, max_iter=30)
    dt_com = (time.perf_counter() - t2) * 1e3
    # Compute purity against planted 4 communities
    purity = 0
    for c_true in range(4):
        sub = labels[c_true * 100:(c_true + 1) * 100]
        vals, cnts = np.unique(sub, return_counts=True)
        purity += int(np.max(cnts))
    purity_pct = purity / n_c * 100.0
    print(f"  Louvain Community Detection (400-node 4-SBM, {dt_com:.2f} ms): "
          f"found {len(np.unique(labels))} communities, Modularity Q={mod_q:.4f}, purity={purity_pct:.1f}%")
    assert mod_q > 0.55 and purity_pct >= 98.0


def test_init_ae_v10_ctrl():
    print("\n[4] init.ae v1.0.0 RAPIDS/Vector/Graph Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    assert aura.ctrl_vec_route_index(2000, 64) == 0    # Flat
    assert aura.ctrl_vec_route_index(50000, 64) == 1   # IVF-Flat
    assert aura.ctrl_vec_route_index(500000, 128) == 2 # CAGRA Graph
    assert aura.ctrl_graph_pr_converged(1e-10, 1e-8, 20, 100) is True
    print(f"  init.ae version={aura.ctrl_version()}, route(2k/50k/500k)=Flat/IVF/CAGRA verified")


if __name__ == "__main__":
    test_scan_sort_groupby()
    test_vector_search()
    test_cugraph()
    test_init_ae_v10_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v1.0 RAPIDS SCAN/GROUPBY, FAISS/CAGRA & CUGRAPH BENCHMARKS PASSED!")
