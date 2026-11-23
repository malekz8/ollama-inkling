package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// fakeLiveOnlyCache models cache.TieredKVCache's snapshot contract: a KV
// cache that can rewind its live state (Restore(nil, target)) but issues no
// snapshots, so nothing it held survives once the live state moves on.
type fakeLiveOnlyCache struct{ fakeRewindableCache }

func (c *fakeLiveOnlyCache) feed(tokens []int32) {
	c.pending.feedCapturing(len(c.tokens), tokens,
		func(from, reached int) cache.Snapshot { return nil },
		func(seg []int32) { c.tokens = append(c.tokens, seg...) })
}
func (c *fakeLiveOnlyCache) Snapshot(int) cache.Snapshot { return nil }
func (c *fakeLiveOnlyCache) Restore(s cache.Snapshot, target int) bool {
	if s != nil {
		return false
	}
	return c.fakeRewindableCache.Restore(nil, target)
}
func (c *fakeLiveOnlyCache) Merge(p, ch cache.Snapshot) cache.Snapshot {
	for _, s := range []cache.Snapshot{p, ch} {
		if s != nil {
			s.Close()
		}
	}
	return nil
}
func (c *fakeLiveOnlyCache) Split(s cache.Snapshot, _ int) (cache.Snapshot, cache.Snapshot) {
	if s != nil {
		s.Close()
	}
	return nil, nil
}

// newInklingEnv mirrors Inkling's per-visit layout: a sliding-window KV cache
// or a global KV cache (tiered = live-only), then recurrent conv states.
func newInklingEnv(tiered bool) *hybridEnv {
	tr := &snapshotTracker{}
	global := func() cache.Cache {
		if tiered {
			return &fakeLiveOnlyCache{fakeRewindableCache{tracker: tr}}
		}
		return &fakeRewindableCache{tracker: tr}
	}
	var caches []cache.Cache
	for visit := range 4 {
		if visit%2 == 0 {
			caches = append(caches, &fakeSlidingWindowCache{maxSize: 4, tracker: tr})
		} else {
			caches = append(caches, global())
		}
		caches = append(caches, &fakeRecurrentCache{tracker: tr})
	}
	return &hybridEnv{pc: &prefixCache{caches: caches}}
}

// TestInklingAgentTurnsReuseThePrompt drives an agent conversation the way a
// harness sends it: each turn re-sends the previous prompt, the previous reply
// re-rendered without its thinking (so it diverges right after the old prompt),
// and a tool result. Every turn must resume near the old prompt's end.
func TestInklingAgentTurnsReuseThePrompt(t *testing.T) {
	for _, tiered := range []bool{false, true} {
		name := map[bool]string{false: "bf16", true: "tiered"}[tiered]
		t.Run(name, func(t *testing.T) {
			logs := captureWarns(t)
			e := newInklingEnv(tiered)
			ts := &tokenStream{}
			begins := &beginLog{t: t, logs: logs}

			prompt := ts.fresh(60)
			e.runRequest(t, prompt, ts.fresh(20)) // thinking + tool call
			begins.next()
			for turn := range 6 {
				prev := len(prompt)
				// re-rendered reply (no thinking) + tool result
				prompt = slices.Concat(prompt, ts.fresh(8), ts.fresh(30))
				e.runRequest(t, prompt, ts.fresh(20))
				_, matched, cached, _ := begins.next()
				if matched < prev {
					t.Fatalf("turn %d: matched %d < previous prompt %d", turn, matched, prev)
				}
				if bound := interval + preThinking; cached < prev-bound {
					t.Errorf("turn %d: cached=%d, want >= %d (previous prompt %d, matched %d)", turn, cached, prev-bound, prev, matched)
				}
			}
		})
	}
}
