package mlxrunner

import (
	"log/slog"
	"os"
	"time"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_INKLING_PROFILE=draft times the drafter of DFlash/DSpark speculative
// decoding: each block proposal (draft forward, vocabulary projection and
// selection) and each context flush, with the stream synchronized before and
// after so queued target work is not counted. The extra syncs make decoding a
// little slower; the timings are logged every 32 proposals.
var draftProfiling = os.Getenv("OLLAMA_INKLING_PROFILE") == "draft"

var draftTimes struct {
	propose, flush     time.Duration
	proposals, flushes int
	rows               int
}

func draftProfileStart() time.Time {
	if !draftProfiling {
		return time.Time{}
	}
	mlx.DefaultStream().Synchronize()
	return time.Now()
}

func draftProfileDone(part *time.Duration, start time.Time, rows int) {
	if !draftProfiling || start.IsZero() {
		return
	}
	mlx.DefaultStream().Synchronize()
	*part += time.Since(start)
	if part == &draftTimes.flush {
		draftTimes.flushes++
		return
	}
	draftTimes.proposals++
	draftTimes.rows += rows
	if draftTimes.proposals%32 == 0 {
		ms := func(d time.Duration, n int) float64 { return float64(d.Microseconds()) / 1e3 / float64(max(n, 1)) }
		slog.Info("draft profile", "proposals", draftTimes.proposals, "rows_per_proposal", float64(draftTimes.rows)/float64(draftTimes.proposals),
			"ms_per_proposal", ms(draftTimes.propose, draftTimes.proposals), "flushes", draftTimes.flushes, "ms_per_flush", ms(draftTimes.flush, draftTimes.flushes))
	}
}
