package main

/*
#include <stdint.h>
*/
import "C"
import (
	"unsafe"

	"aether/assets/rt"
)

var cachedVersion *C.char

//export aura_ctrl_version
func aura_ctrl_version() *C.char {
	if cachedVersion == nil {
		cachedVersion = C.CString(version())
	}
	return cachedVersion
}

// ---- v0.3 LLM / DeepInfer-ECS Control Plane ----

//export aura_ctrl_ngram_propose
func aura_ctrl_ngram_propose(
	historyPtr *C.int32_t,
	historyLen C.int,
	maxLen C.int,
	nMin C.int,
	nMax C.int,
	outPtr *C.int32_t,
) C.int {
	if historyPtr == nil || historyLen <= 0 || maxLen <= 0 || outPtr == nil {
		return 0
	}
	src := unsafe.Slice(historyPtr, int(historyLen))
	hist := make([]int, int(historyLen))
	for i, v := range src {
		hist[i] = int(v)
	}
	res := ctrl_ngram_propose(&rt.List[int]{S: hist}, int(maxLen), int(nMin), int(nMax))
	if res == nil || len(res.S) == 0 {
		return 0
	}
	n := len(res.S)
	if n > int(maxLen) {
		n = int(maxLen)
	}
	dst := unsafe.Slice(outPtr, n)
	for i := 0; i < n; i++ {
		dst[i] = C.int32_t(res.S[i])
	}
	return C.int(n)
}

//export aura_ctrl_match_prefix
func aura_ctrl_match_prefix(
	draftPtr *C.int32_t,
	draftLen C.int,
	picksPtr *C.int32_t,
	picksLen C.int,
) C.int {
	if draftPtr == nil || picksPtr == nil || draftLen <= 0 || picksLen <= 0 {
		return 0
	}
	dSrc := unsafe.Slice(draftPtr, int(draftLen))
	pSrc := unsafe.Slice(picksPtr, int(picksLen))
	dList := make([]int, int(draftLen))
	pList := make([]int, int(picksLen))
	for i, v := range dSrc {
		dList[i] = int(v)
	}
	for i, v := range pSrc {
		pList[i] = int(v)
	}
	return C.int(ctrl_match_prefix(&rt.List[int]{S: dList}, &rt.List[int]{S: pList}))
}

//export aura_ctrl_should_halt
func aura_ctrl_should_halt(
	haltProb C.double,
	loopIdx C.int,
	maxLoops C.int,
	threshold C.double,
) C.int {
	if ctrl_should_halt(float64(haltProb), int(loopIdx), int(maxLoops), float64(threshold)) {
		return 1
	}
	return 0
}

//export aura_ctrl_plan_spec_k
func aura_ctrl_plan_spec_k(
	remaining C.int,
	specDraftMax C.int,
	acceptanceEwma C.double,
	isGreedy C.int,
) C.int {
	return C.int(ctrl_plan_spec_k(
		int(remaining),
		int(specDraftMax),
		float64(acceptanceEwma),
		isGreedy != 0,
	))
}

//export aura_ctrl_dspark_varlen_k
func aura_ctrl_dspark_varlen_k(
	confPtr *C.double,
	confLen C.int,
	maxK C.int,
	minCumConf C.double,
	minStepConf C.double,
) C.int {
	if confPtr == nil || confLen <= 0 || maxK <= 0 {
		return 0
	}
	src := unsafe.Slice(confPtr, int(confLen))
	confs := make([]float64, int(confLen))
	for i, v := range src {
		confs[i] = float64(v)
	}
	return C.int(ctrl_dspark_varlen_k(
		&rt.List[float64]{S: confs},
		int(maxK),
		float64(minCumConf),
		float64(minStepConf),
	))
}

//export aura_ctrl_swa_replay_window
func aura_ctrl_swa_replay_window(
	promptLen C.int,
	keepTokens C.int,
	compact C.int,
) C.int {
	return C.int(ctrl_swa_replay_window(
		int(promptLen),
		int(keepTokens),
		compact != 0,
	))
}

// ---- v0.4–v0.6 Scientific, MD, CFD, FEA, Seismic FWI Control Plane ----

//export aura_ctrl_krylov_should_stop
func aura_ctrl_krylov_should_stop(relRes C.double, tol C.double, iterIdx C.int, maxIter C.int) C.int {
	if ctrl_krylov_should_stop(float64(relRes), float64(tol), int(iterIdx), int(maxIter)) {
		return 1
	}
	return 0
}

//export aura_ctrl_md_pme_grid
func aura_ctrl_md_pme_grid(boxLen C.double, targetSpacing C.double) C.int {
	return C.int(ctrl_md_pme_grid(float64(boxLen), float64(targetSpacing)))
}

//export aura_ctrl_cfd_cfl_dt
func aura_ctrl_cfd_cfl_dt(dx C.double, dy C.double, maxU C.double, maxV C.double, maxC C.double, cfl C.double) C.double {
	return C.double(ctrl_cfd_cfl_dt(float64(dx), float64(dy), float64(maxU), float64(maxV), float64(maxC), float64(cfl)))
}

//export aura_ctrl_fea_nr_converged
func aura_ctrl_fea_nr_converged(resNorm C.double, forceNorm C.double, tol C.double, iterIdx C.int, maxIter C.int) C.int {
	if ctrl_fea_nr_converged(float64(resNorm), float64(forceNorm), float64(tol), int(iterIdx), int(maxIter)) {
		return 1
	}
	return 0
}

//export aura_ctrl_fwi_step_size
func aura_ctrl_fwi_step_size(gradInf C.double, maxDv C.double, backtrackLevel C.int) C.double {
	return C.double(ctrl_fwi_step_size(float64(gradInf), float64(maxDv), int(backtrackLevel)))
}

// ---- v0.7 Genomics & CT/MRI Reconstruction Control Plane ----

//export aura_ctrl_bio_mapq
func aura_ctrl_bio_mapq(bestScore C.int, secondScore C.int, matchScore C.int) C.int {
	return C.int(ctrl_bio_mapq(int(bestScore), int(secondScore), int(matchScore)))
}

//export aura_ctrl_bio_pass_qc
func aura_ctrl_bio_pass_qc(score C.int, mapq C.int, minScore C.int, minMapq C.int) C.int {
	if ctrl_bio_pass_qc(int(score), int(mapq), int(minScore), int(minMapq)) {
		return 1
	}
	return 0
}

//export aura_ctrl_ct_plan_mode
func aura_ctrl_ct_plan_mode(nAngles C.int, imgSize C.int) C.int {
	return C.int(ctrl_ct_plan_mode(int(nAngles), int(imgSize)))
}

//export aura_ctrl_mri_fista_next_t
func aura_ctrl_mri_fista_next_t(tCurr C.double) C.double {
	return C.double(ctrl_mri_fista_next_t(float64(tCurr)))
}

// ---- v0.8 Rendering Control Plane ----

//export aura_ctrl_rt_rr_prob
func aura_ctrl_rt_rr_prob(maxThroughput C.double, bounce C.int, minBounces C.int) C.double {
	return C.double(ctrl_rt_rr_prob(float64(maxThroughput), int(bounce), int(minBounces)))
}

//export aura_ctrl_rt_denoise_passes
func aura_ctrl_rt_denoise_passes(spp C.int) C.int {
	return C.int(ctrl_rt_denoise_passes(int(spp)))
}

//export aura_ctrl_rt_vol_step
func aura_ctrl_rt_vol_step(voxelSize C.double, maxSigmaT C.double) C.double {
	return C.double(ctrl_rt_vol_step(float64(voxelSize), float64(maxSigmaT)))
}

// ---- v0.9 Quantitative Finance Control Plane ----

//export aura_ctrl_fin_kelly_fraction
func aura_ctrl_fin_kelly_fraction(winProb C.double, winLossRatio C.double, maxLeverage C.double) C.double {
	return C.double(ctrl_fin_kelly_fraction(float64(winProb), float64(winLossRatio), float64(maxLeverage)))
}

//export aura_ctrl_fin_var_breach
func aura_ctrl_fin_var_breach(curVar C.double, varLimit C.double, curDd C.double, maxDdLimit C.double) C.int {
	return C.int(ctrl_fin_var_breach(float64(curVar), float64(varLimit), float64(curDd), float64(maxDdLimit)))
}

//export aura_ctrl_fin_mc_paths_needed
func aura_ctrl_fin_mc_paths_needed(targetSe C.double, pilotStd C.double, minPaths C.int, maxPaths C.int) C.int {
	return C.int(ctrl_fin_mc_paths_needed(float64(targetSe), float64(pilotStd), int(minPaths), int(maxPaths)))
}

// ---- v1.0 RAPIDS / Vector / cuGraph Control Plane ----

//export aura_ctrl_vec_route_index
func aura_ctrl_vec_route_index(nDb C.int, dim C.int) C.int {
	return C.int(ctrl_vec_route_index(int(nDb), int(dim)))
}

//export aura_ctrl_vec_plan_nprobe
func aura_ctrl_vec_plan_nprobe(nList C.int, targetRecall C.double) C.int {
	return C.int(ctrl_vec_plan_nprobe(int(nList), float64(targetRecall)))
}

//export aura_ctrl_graph_pr_converged
func aura_ctrl_graph_pr_converged(l1Diff C.double, tol C.double, iterIdx C.int, maxIter C.int) C.int {
	if ctrl_graph_pr_converged(float64(l1Diff), float64(tol), int(iterIdx), int(maxIter)) {
		return 1
	}
	return 0
}

// ---- v1.1 zkSNARK Control Plane ----

//export aura_ctrl_zk_msm_window_bits
func aura_ctrl_zk_msm_window_bits(nPoints C.int) C.int {
	return C.int(ctrl_zk_msm_window_bits(int(nPoints)))
}

//export aura_ctrl_zk_ntt_pad_size
func aura_ctrl_zk_ntt_pad_size(lenA C.int, lenB C.int) C.int {
	return C.int(ctrl_zk_ntt_pad_size(int(lenA), int(lenB)))
}

// ---- v1.2 Video Processing Control Plane ----

//export aura_ctrl_vid_denoise_strength
func aura_ctrl_vid_denoise_strength(noiseSigma C.double) C.double {
	return C.double(ctrl_vid_denoise_strength(float64(noiseSigma)))
}

//export aura_ctrl_vid_stab_radius
func aura_ctrl_vid_stab_radius(fps C.double, jitterPx C.double) C.int {
	return C.int(ctrl_vid_stab_radius(float64(fps), float64(jitterPx)))
}

//export aura_ctrl_vid_sr_sharpness
func aura_ctrl_vid_sr_sharpness(scale C.double) C.double {
	return C.double(ctrl_vid_sr_sharpness(float64(scale)))
}

// ---- v1.3 DOCA / 5G PHY / Routing Control Plane ----

//export aura_ctrl_phy5g_mcs_select
func aura_ctrl_phy5g_mcs_select(snrDb C.double) C.int {
	return C.int(ctrl_phy5g_mcs_select(float64(snrDb)))
}

//export aura_ctrl_net_rss_queue
func aura_ctrl_net_rss_queue(rssHash C.int, nQueues C.int) C.int {
	return C.int(ctrl_net_rss_queue(int(rssHash), int(nQueues)))
}

//export aura_ctrl_route_ecmp_select
func aura_ctrl_route_ecmp_select(flowHash C.int, nPaths C.int) C.int {
	return C.int(ctrl_route_ecmp_select(int(flowHash), int(nPaths)))
}

// ---- v1.4 Robotics Control Plane ----

//export aura_ctrl_rob_icp_converged
func aura_ctrl_rob_icp_converged(prevRmse C.double, curRmse C.double, tol C.double, iterIdx C.int, maxIter C.int) C.int {
	if ctrl_rob_icp_converged(float64(prevRmse), float64(curRmse), float64(tol), int(iterIdx), int(maxIter)) {
		return 1
	}
	return 0
}

//export aura_ctrl_rob_ekf_mahalanobis_gate
func aura_ctrl_rob_ekf_mahalanobis_gate(innovSq C.double, chi2Thresh C.double) C.int {
	if ctrl_rob_ekf_mahalanobis_gate(float64(innovSq), float64(chi2Thresh)) {
		return 1
	}
	return 0
}

//export aura_ctrl_rob_plan_safety_speed
func aura_ctrl_rob_plan_safety_speed(minObsDist C.double, maxSpeed C.double, stopDist C.double) C.double {
	return C.double(ctrl_rob_plan_safety_speed(float64(minObsDist), float64(maxSpeed), float64(stopDist)))
}

// ---- v1.5 Pro Control Plane ----

//export aura_ctrl_opt_lbfgs_converged
func aura_ctrl_opt_lbfgs_converged(gradNorm C.double, tol C.double, iterIdx C.int, maxIter C.int) C.int {
	if ctrl_opt_lbfgs_converged(float64(gradNorm), float64(tol), int(iterIdx), int(maxIter)) {
		return 1
	}
	return 0
}

//export aura_ctrl_rob_rrt_step
func aura_ctrl_rob_rrt_step(mapDiag C.double) C.double {
	return C.double(ctrl_rob_rrt_step(float64(mapDiag)))
}

//export aura_ctrl_qp_admm_rho
func aura_ctrl_qp_admm_rho(trace_p C.double, n C.int) C.double {
	return C.double(ctrl_qp_admm_rho(float64(trace_p), int(n)))
}

//export aura_ctrl_vec_pq_subspaces
func aura_ctrl_vec_pq_subspaces(dim C.int, target_compression C.double) C.int {
	return C.int(ctrl_vec_pq_subspaces(int(dim), float64(target_compression)))
}

//export aura_ctrl_fin_iv_init_guess
func aura_ctrl_fin_iv_init_guess(spot C.double, strike C.double, t C.double, price C.double) C.double {
	return C.double(ctrl_fin_iv_init_guess(float64(spot), float64(strike), float64(t), float64(price)))
}

//export aura_ctrl_vid_of_pyramid_levels
func aura_ctrl_vid_of_pyramid_levels(width C.int, height C.int, max_disp C.double) C.int {
	return C.int(ctrl_vid_of_pyramid_levels(int(width), int(height), float64(max_disp)))
}

//export aura_ctrl_phy5g_pilot_spacing
func aura_ctrl_phy5g_pilot_spacing(delay_spread_ns C.double, subc_spacing_khz C.double) C.int {
	return C.int(ctrl_phy5g_pilot_spacing(float64(delay_spread_ns), float64(subc_spacing_khz)))
}

//export aura_ctrl_rob_mpc_horizon
func aura_ctrl_rob_mpc_horizon(speed C.double, dt C.double, lookahead_m C.double) C.int {
	return C.int(ctrl_rob_mpc_horizon(float64(speed), float64(dt), float64(lookahead_m)))
}

//export aura_ctrl_llm_flash_tile_size
func aura_ctrl_llm_flash_tile_size(seq_len C.int, head_dim C.int) C.int {
	return C.int(ctrl_llm_flash_tile_size(int(seq_len), int(head_dim)))
}

//export aura_ctrl_fin_sabr_atm_eps
func aura_ctrl_fin_sabr_atm_eps(forward C.double) C.double {
	return C.double(ctrl_fin_sabr_atm_eps(float64(forward)))
}

//export aura_ctrl_vid_canny_thresholds
func aura_ctrl_vid_canny_thresholds(grad_mean C.double, grad_std C.double) C.double {
	return C.double(ctrl_vid_canny_thresholds(float64(grad_mean), float64(grad_std)))
}

//export aura_ctrl_net_qos_color
func aura_ctrl_net_qos_color(tokens_c C.double, tokens_p C.double, pkt_bytes C.int) C.int {
	return C.int(ctrl_net_qos_color(float64(tokens_c), float64(tokens_p), int(pkt_bytes)))
}

//export aura_ctrl_rob_ukf_kappa
func aura_ctrl_rob_ukf_kappa(state_dim C.int) C.double {
	return C.double(ctrl_rob_ukf_kappa(int(state_dim)))
}

//export aura_ctrl_zk_poseidon_rounds
func aura_ctrl_zk_poseidon_rounds(security_bits C.int) C.int {
	return C.int(ctrl_zk_poseidon_rounds(int(security_bits)))
}

//export aura_ctrl_llm_moe_capacity
func aura_ctrl_llm_moe_capacity(n_tokens C.int, top_k C.int, n_experts C.int, capacity_factor C.double) C.int {
	return C.int(ctrl_llm_moe_capacity(int(n_tokens), int(top_k), int(n_experts), float64(capacity_factor)))
}

//export aura_ctrl_pde_mg_cycles
func aura_ctrl_pde_mg_cycles(grid_n C.int, tol C.double) C.int {
	return C.int(ctrl_pde_mg_cycles(int(grid_n), float64(tol)))
}

//export aura_ctrl_fin_bl_tau
func aura_ctrl_fin_bl_tau(n_obs C.int) C.double {
	return C.double(ctrl_fin_bl_tau(int(n_obs)))
}

//export aura_ctrl_vid_ransac_iters
func aura_ctrl_vid_ransac_iters(outlier_ratio C.double, min_samples C.int) C.int {
	return C.int(ctrl_vid_ransac_iters(float64(outlier_ratio), int(min_samples)))
}

//export aura_ctrl_phy5g_polar_rate_k
func aura_ctrl_phy5g_polar_rate_k(n_code C.int, snr_db C.double) C.int {
	return C.int(ctrl_phy5g_polar_rate_k(int(n_code), float64(snr_db)))
}

//export aura_ctrl_rob_dwa_sim_time
func aura_ctrl_rob_dwa_sim_time(cur_speed C.double, min_obs_dist C.double) C.double {
	return C.double(ctrl_rob_dwa_sim_time(float64(cur_speed), float64(min_obs_dist)))
}

//export aura_ctrl_npu_should_offload
func aura_ctrl_npu_should_offload(flops C.double, transfer_bytes C.double, npu_tops C.double, link_gbps C.double) C.int {
	if ctrl_npu_should_offload(float64(flops), float64(transfer_bytes), float64(npu_tops), float64(link_gbps)) {
		return 1
	}
	return 0
}

//export aura_ctrl_npu_sram_tile_m
func aura_ctrl_npu_sram_tile_m(m C.int, k C.int, n_tile C.int, sram_bytes C.int, elem_bytes C.int) C.int {
	return C.int(ctrl_npu_sram_tile_m(int(m), int(k), int(n_tile), int(sram_bytes), int(elem_bytes)))
}

//export aura_ctrl_npu_quant_bits
func aura_ctrl_npu_quant_bits(snr_target_db C.double, is_attention_sink C.int) C.int {
	return C.int(ctrl_npu_quant_bits(float64(snr_target_db), is_attention_sink != 0))
}

//export aura_ctrl_rt_arena_mb
func aura_ctrl_rt_arena_mb(max_seq_len C.int, d_model C.int, n_experts C.int) C.int {
	return C.int(ctrl_rt_arena_mb(int(max_seq_len), int(d_model), int(n_experts)))
}

//export aura_ctrl_rt_choose_executor
func aura_ctrl_rt_choose_executor(n_tasks C.int, flops_per_task C.double) C.int {
	return C.int(ctrl_rt_choose_executor(int(n_tasks), float64(flops_per_task)))
}

//export aura_ctrl_comm_select_algo
func aura_ctrl_comm_select_algo(msg_bytes C.int, n_ranks C.int) C.int {
	return C.int(ctrl_comm_select_algo(int(msg_bytes), int(n_ranks)))
}

//export aura_ctrl_llm_kv_quant_mode
func aura_ctrl_llm_kv_quant_mode(ctx_len C.int, vram_budget_mb C.int) C.int {
	return C.int(ctrl_llm_kv_quant_mode(int(ctx_len), int(vram_budget_mb)))
}

//export aura_ctrl_het_select_device
func aura_ctrl_het_select_device(has_gpu C.int, has_npu C.int, flops C.double, arith_intensity C.double) C.int {
	return C.int(ctrl_het_select_device(has_gpu != 0, has_npu != 0, float64(flops), float64(arith_intensity)))
}

//export aura_ctrl_ling3_prefer_host_moe
func aura_ctrl_ling3_prefer_host_moe(n_tokens C.int, layer_bytes_mb C.int, pcie_gbps C.double, cpu_threads C.int) C.int {
	if ctrl_ling3_prefer_host_moe(int(n_tokens), int(layer_bytes_mb), float64(pcie_gbps), int(cpu_threads)) {
		return 1
	}
	return 0
}

//export aura_ctrl_lora_stream_chunk_tokens
func aura_ctrl_lora_stream_chunk_tokens(seq_len C.int, vram_free_mb C.int, hidden_size C.int) C.int {
	return C.int(ctrl_lora_stream_chunk_tokens(int(seq_len), int(vram_free_mb), int(hidden_size)))
}

//export aura_ctrl_deepgemm_select_block_n
func aura_ctrl_deepgemm_select_block_n(n_out C.int, n_threads C.int) C.int {
	return C.int(ctrl_deepgemm_select_block_n(int(n_out), int(n_threads)))
}

//export aura_ctrl_deepgemm_use_vnni_promo
func aura_ctrl_deepgemm_use_vnni_promo(isa_level C.int, group_size C.int, k_dim C.int) C.int {
	if ctrl_deepgemm_use_vnni_promo(int(isa_level), int(group_size), int(k_dim)) {
		return 1
	}
	return 0
}

//export aura_ctrl_deepgemm_moe_layout
func aura_ctrl_deepgemm_moe_layout(n_tokens C.int, n_experts C.int, is_graph_decode C.int) C.int {
	return C.int(ctrl_deepgemm_moe_layout(int(n_tokens), int(n_experts), is_graph_decode != 0))
}
