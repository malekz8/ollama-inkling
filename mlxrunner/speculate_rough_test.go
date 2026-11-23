package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// roughModel reports fixed rough verify rows (an approximate verify path).
type roughModel struct {
	schedulingModel
	rough  []bool
	begins int
}

func (m *roughModel) BeginVerify()      { m.begins++ }
func (m *roughModel) RoughRows() []bool { return m.rough }

// Acceptance stops at the first rough row f: drafts before it are kept, draft
// f (accepted by row f-1) is the next token, nothing of row f or later stays
// in the cache, and a cap is not a rejection. Rejections before f are untouched.
func TestAcceptDraftsStopsAtRoughRow(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{6})
		for _, tc := range []struct {
			name               string
			rough              []bool
			current            int32
			drafts, want       []int32
			accepted, observed int
			kept               []float32
		}{
			{"no rough rows", []bool{false, false, false, false}, 1, []int32{2, 3, 4}, []int32{2, 3, 4, 5}, 3, 3, []float32{0, 1, 2, 3, 4}},
			{"rough row 2", []bool{false, false, true, false}, 1, []int32{2, 3, 4}, []int32{2, 3}, 1, 1, []float32{0, 1, 2}},
			{"rough row 1", []bool{false, true, true, true}, 1, []int32{2, 3, 4}, []int32{2}, 0, 0, []float32{0, 1}},
			{"rejected before the rough row", []bool{false, false, false, true}, 2, []int32{3, 7, 7}, []int32{3, 4}, 1, 3, []float32{0, 2, 3}},
			{"model reports nothing", nil, 1, []int32{2, 3, 4}, []int32{2, 3, 4, 5}, 3, 3, []float32{0, 1, 2, 3, 4}},
		} {
			m := &roughModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6}}}, rough: tc.rough}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
			cs := m.NewCaches()
			m.Forward(&batch.Batch{InputIDs: mlx.FromValues([]int32{0}, 1, 1), SeqOffsets: []int32{0}, SeqQueryLens: []int32{1}}, cache.Layers(cs))
			r.Sampler.Add(0, sample.Options{Temperature: 0}, []int32{0})
			position := 1
			round := draftRound{
				s:        &speculationSession{spec: &speculation{r: r, slotID: 0, targets: cs}, drafter: nopDrafter{}},
				position: &position, current: sample.Result{Token: mlx.FromValues([]int32{tc.current}, 1)},
				candidates: &draftCandidates{tokens: mlx.FromValues(tc.drafts, 1, len(tc.drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(tc.drafts), nil)},
			}
			out := r.acceptDrafts([]draftRound{round})[0]
			if out.err != nil || !slices.Equal(resultIDs(out.results), tc.want) || out.accepted != tc.accepted || out.observed != tc.observed {
				t.Fatalf("%s: results %v accepted %d observed %d error %v", tc.name, resultIDs(out.results), out.accepted, out.observed, out.err)
			}
			if position != len(tc.kept) || cs[0].Offset() != len(tc.kept) || !slices.Equal(cs[0].State()[0].Floats(), tc.kept) {
				t.Fatalf("%s: position %d offset %d cache %v, want %v", tc.name, position, cs[0].Offset(), cs[0].State()[0].Floats(), tc.kept)
			}
			if m.begins != 1 {
				t.Fatalf("%s: BeginVerify called %d times", tc.name, m.begins)
			}
			wantCaps := 0
			if tc.accepted < len(tc.drafts) && tc.name != "rejected before the rough row" {
				wantCaps = 1
			}
			if round.s.stats.roughCaps != wantCaps {
				t.Fatalf("%s: rough caps %d, want %d", tc.name, round.s.stats.roughCaps, wantCaps)
			}
			for _, snapshot := range cs[0].TakeSnapshots() {
				if snapshot != nil {
					snapshot.Close()
				}
			}
			cs[0].Free()
			r.Sampler.Free()
		}
	})
}

func TestFirstRoughRow(t *testing.T) {
	for _, tc := range []struct {
		rough []bool
		want  int
	}{{nil, 0}, {[]bool{true}, 0}, {[]bool{true, false, true}, 2}, {[]bool{false, true}, 1}} {
		if got := firstRoughRow(tc.rough); got != tc.want {
			t.Errorf("firstRoughRow(%v) = %d, want %d", tc.rough, got, tc.want)
		}
	}
}
