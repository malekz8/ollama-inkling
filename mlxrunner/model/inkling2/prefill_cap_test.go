package inkling2

import "testing"

func TestPrefillChunkFor(t *testing.T) {
	const heads = 24
	budget := DefaultChunkScratchBytes
	cases := map[int]int{0: 1024, 4096: 256, 16384: 64, 32768: 64}
	for offset, want := range cases {
		if got := prefillChunkFor(offset, heads, budget); got != want {
			t.Errorf("offset %d: chunk %d, want %d", offset, got, want)
		}
		if got := prefillChunkFor(offset, heads, 1<<40); got != 2048 {
			t.Errorf("offset %d with a huge budget: chunk %d, want 2048", offset, got)
		}
	}
}
