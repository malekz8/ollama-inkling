package inkling2

import (
	"slices"
	"testing"
)

func TestPrefetchTauList(t *testing.T) {
	const e, k = 8, 4
	c := &expertCache{experts: e}
	c.cfg.Threshold = thresholdPolicy{Rule: thresholdWeight, Tau: 0.15}
	c.cfg.DraftRows = draftRowPolicy{On: true, Tau: 0.3}
	p := &prefetcher{c: c, cfg: prefetchConfig{Predictor: prefetchTau, N: 2}}
	// Row 0: top-4 by selection are 0,1,2,3 with sigmoids 0.4,0.3,0.2,0.1
	// (weights 0.4,0.3,0.2,0.1). Row 1 (a draft row): top-4 are 4,5,6,7 with
	// weights 0.35,0.25,0.25,0.15. Expert 7 has a high sigmoid but a low
	// selection score, so it is not in row 0's top-4.
	sel := []float32{
		9, 8, 7, 6, 0, 0, 0, 1,
		0, 0, 0, 0, 9, 8, 7, 6,
	}
	sig := []float32{
		0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0.9,
		0, 0, 0, 0, 0.35, 0.25, 0.25, 0.15,
	}
	scores := append(slices.Clone(sel), sig...)
	none := func(int) bool { return false }

	// Plain forward: row 1 uses the visit tau 0.15 too.
	if got, want := p.tauList(scores, 0, k, none), []int{0, 4, 1, 5}; !slices.Equal(got, want) {
		t.Fatalf("plain: got %v, want %v", got, want)
	}
	// Verify forward: the draft row needs 0.3.
	c.verify.on = true
	if got, want := p.tauList(scores, 0, k, none), []int{0, 4, 1}; !slices.Equal(got, want) {
		t.Fatalf("verify: got %v, want %v", got, want)
	}
	// Resident experts are skipped before the per-row cap.
	if got, want := p.tauList(scores, 0, k, func(x int) bool { return x == 0 }), []int{4, 1, 2}; !slices.Equal(got, want) {
		t.Fatalf("skip: got %v, want %v", got, want)
	}
}
