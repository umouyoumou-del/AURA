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
