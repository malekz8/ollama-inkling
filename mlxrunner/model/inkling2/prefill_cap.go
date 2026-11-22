package inkling2

import (
	"os"
	"strconv"

	"github.com/ollama/ollama/mlx"
)

// PrefillChunkCap bounds the runner's prefill chunk on devices without the
// fused relative-position prefill kernel (base M-series chips). There the
// global layers build dense float32 bias, score and mask buffers of about
// 3 x heads x chunk x keys, which reach several GB per chunk at long context
// with the runner's fixed 2,048-token chunks. The cap is the largest power of
// two from 2,048 down to 64 whose buffers fit OLLAMA_INKLING_PREFILL_SCRATCH_MB
// (default 512). It returns 0 (no cap) when the fused kernel is available.
func (m *targetModel) PrefillChunkCap(offset int) int {
	if mlx.SupportsRelativeAttentionPrefill() {
		return 0
	}
	return prefillChunkFor(offset, m.config.Heads, prefillScratchBytes())
}

func prefillScratchBytes() int64 {
	if v, err := strconv.Atoi(os.Getenv("OLLAMA_INKLING_PREFILL_SCRATCH_MB")); err == nil && v > 0 {
		return int64(v) << 20
	}
	return DefaultChunkScratchBytes
}

// prefillChunkFor is the largest power of two from 2,048 down to 64 whose
// dense attention buffers at offset fit budget.
func prefillChunkFor(offset, heads int, budget int64) int {
	q := 2048
	for q > 64 && int64(12*heads)*int64(q)*int64(offset+q) > budget {
		q /= 2
	}
	return q
}
