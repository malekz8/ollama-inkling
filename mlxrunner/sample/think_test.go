package sample

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Vocabulary of 6: token 4 opens thinking, 5 closes it, token 1 is the
// penalized marker. Base logits prefer 1 by a margin smaller than the bias,
// so greedy picks 1 outside thinking and 2 inside.
var (
	testThink = &ThinkBias{Open: []int32{4}, Close: []int32{5}, Tokens: []int32{1}, Bias: -10}
	baseRow   = []float32{0, 5, 4, 0, 0, 0}
	openRow   = []float32{0, 0, 0, 0, 9, 0}
	closeRow  = []float32{0, 0, 0, 0, 0, 9}
)

func sampled(t *mlxtest.T, s *Sampler, ids []int, logits *mlx.Array) []int32 {
	t.Helper()
	tok := s.Sample(ids, logits).Token
	mlx.Eval(tok)
	return tok.Ints()
}

func TestThinkBiasGatesOnPrompt(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := New(128)
		t.Cleanup(s.Free)
		s.SetThinkBias(testThink)
		s.Add(0, Options{}, []int32{0})       // outside
		s.Add(1, Options{}, []int32{0, 4, 0}) // inside
		s.Add(2, Options{}, []int32{4, 0, 5}) // closed again
		got := sampled(t, s, []int{0, 1, 2}, batchLogits(baseRow, baseRow, baseRow))
		if want := []int32{1, 2, 1}; !slices.Equal(got, want) {
			t.Fatalf("tokens = %v, want %v", got, want)
		}
		// Serial path (different options per slot) gates the same way.
		s.Add(3, Options{Temperature: 0, TopK: 3}, []int32{4})
		got = sampled(t, s, []int{3, 0}, batchLogits(baseRow, baseRow))
		if want := []int32{2, 1}; !slices.Equal(got, want) {
			t.Fatalf("serial tokens = %v, want %v", got, want)
		}
	})
}

func TestThinkBiasFollowsSampledTokens(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := New(128)
		t.Cleanup(s.Free)
		s.SetThinkBias(testThink)
		s.Add(0, Options{}, []int32{0})
		steps := []struct {
			row  []float32
			want int32
		}{
			{baseRow, 1}, {openRow, 4}, {baseRow, 2}, {baseRow, 2}, {closeRow, 5}, {baseRow, 1},
		}
		for i, st := range steps {
			if got := sampled(t, s, []int{0}, slotLogits(st.row))[0]; got != st.want {
				t.Fatalf("step %d token = %d, want %d", i, got, st.want)
			}
		}
	})
}

func TestThinkBiasDraftChainRows(t *testing.T) {
	for _, opts := range []Options{{}, {RepeatLastN: 8, RepeatPenalty: 2}} {
		mlxtest.Run(t, func(t *mlxtest.T) {
			s := New(128)
			t.Cleanup(s.Free)
			s.SetThinkBias(testThink)
			s.Add(0, opts, []int32{0})
			drafts := mlx.NewArrayInt32([]int32{4, 0, 5}, []int32{1, 3})
			logits := batchLogits(baseRow, baseRow, baseRow, baseRow)
			// Row i sees drafts[:i]: [], [4], [4 0], [4 0 5].
			want := []int32{1, 2, 2, 1}
			scores := s.SpeculativeScores(0, logits, drafts).Argmax(-1, false).AsType(mlx.DTypeInt32)
			dist := s.Distribution(0, logits, drafts)
			mlx.Eval(scores, dist.IDs)
			if got := scores.Ints(); !slices.Equal(got, want) {
				t.Fatalf("opts %+v: speculative argmax = %v, want %v", opts, got, want)
			}
			if got := dist.IDs.Ints(); !slices.Equal(got, want) {
				t.Fatalf("opts %+v: distribution ids = %v, want %v", opts, got, want)
			}
			// Verification does not move the committed gate.
			if got := sampled(t, s, []int{0}, slotLogits(baseRow))[0]; got != 1 {
				t.Fatalf("opts %+v: gate moved by verification: token %d", opts, got)
			}
		})
	}
}

func TestThinkBiasCommit(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := New(128)
		t.Cleanup(s.Free)
		s.SetThinkBias(testThink)
		s.Add(0, Options{}, []int32{0})
		s.Commit(0, []int32{0, 4, 0})
		dist := s.Distribution(0, slotLogits(baseRow), nil)
		mlx.Eval(dist.IDs)
		if got := dist.IDs.Ints()[0]; got != 2 {
			t.Fatalf("after open commit token = %d, want 2", got)
		}
		s.Commit(0, []int32{0, 5})
		dist = s.Distribution(0, slotLogits(baseRow), nil)
		mlx.Eval(dist.IDs)
		if got := dist.IDs.Ints()[0]; got != 1 {
			t.Fatalf("after close commit token = %d, want 1", got)
		}
	})
}

func TestThinkBiasSurvivesFreeAndTurnsOff(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := New(128)
		t.Cleanup(s.Free)
		s.SetThinkBias(testThink)
		s.Free()
		if s.ThinkBias() == nil {
			t.Fatal("Free dropped the think bias")
		}
		s.Add(0, Options{}, []int32{4})
		if got := sampled(t, s, []int{0}, slotLogits(baseRow))[0]; got != 2 {
			t.Fatalf("after Free token = %d, want 2", got)
		}
		s.Remove(0)
		s.SetThinkBias(nil)
		s.Add(1, Options{}, []int32{4})
		if got := sampled(t, s, []int{1}, slotLogits(baseRow))[0]; got != 1 {
			t.Fatalf("bias off: token = %d, want 1", got)
		}
		if s.byID[1].thinking != nil {
			t.Fatal("bias off still allocated a gate")
		}
	})
}

func TestThinkBiasAfter(t *testing.T) {
	cases := []struct {
		start bool
		ids   []int32
		want  bool
	}{
		{false, nil, false}, {true, nil, true}, {false, []int32{4}, true},
		{true, []int32{5}, false}, {false, []int32{4, 1, 5, 4}, true}, {true, []int32{0, 1}, true},
	}
	for _, c := range cases {
		if got := testThink.After(c.start, c.ids); got != c.want {
			t.Errorf("After(%v, %v) = %v, want %v", c.start, c.ids, got, c.want)
		}
	}
}
