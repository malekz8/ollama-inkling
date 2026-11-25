package inkling2

import (
	"os"
	"time"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_INKLING_PROFILE=split evaluates each stage of every visit on its
// own and times it, to split the GPU time of a decode step. The extra syncs
// cost time themselves (one wait per stage), so the totals run above an
// unprofiled step; use the shares, not the sum. Results are unchanged: the
// same graph runs, only in more pieces.
const envProfile = "OLLAMA_INKLING_PROFILE"

var splitProfiling = os.Getenv(envProfile) == "split"

// SplitProfile sums the stage times of profiled forwards.
type SplitProfile struct {
	Forwards int
	Visits   int
	// Pre is the residual mix, loop message gates and norms before
	// attention; Attention the attention and its output conv; FFNInput the
	// residual mix and gate before the router; MoE the expert combine, the
	// FFN output conv and the residual add (after the routing sync, which
	// the expert cache times as SyncWait); Tail the output mix and norm after
	// the last visit.
	Pre, Attention, FFNInput, MoE, Tail time.Duration
	// Head is measured by the caller (the vocabulary projection and what the
	// caller evaluates with it).
}

var splitTimes SplitProfile

// SplitProfileTimes returns and clears the accumulated stage times.
func SplitProfileTimes() SplitProfile {
	out := splitTimes
	splitTimes = SplitProfile{}
	return out
}

// SplitProfiling reports whether OLLAMA_INKLING_PROFILE=split is set.
func SplitProfiling() bool { return splitProfiling }

func splitMark(part *time.Duration, arrays ...*mlx.Array) {
	if !splitProfiling {
		return
	}
	start := time.Now()
	mlx.Eval(arrays...)
	*part += time.Since(start)
}
