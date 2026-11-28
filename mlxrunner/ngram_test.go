package mlxrunner

import (
	"context"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

func TestNgramLookup(t *testing.T) {
	for _, tc := range []struct {
		seq  []int32
		max  int
		want []int32
	}{
		{[]int32{1, 2, 3, 4, 5, 9, 1, 2}, 3, []int32{3, 4, 5}},
		// The latest earlier match wins.
		{[]int32{1, 2, 7, 1, 2, 8, 1, 2}, 4, []int32{8, 1, 2}},
		// Longer patterns win over shorter ones.
		{[]int32{5, 1, 2, 3, 9, 4, 2, 3, 6, 1, 2, 3}, 2, []int32{9, 4}},
		// No repeat, nothing to propose.
		{[]int32{1, 2, 3, 4}, 4, nil},
		// The proposal stops at the end of the stream.
		{[]int32{4, 5, 6, 4, 5}, 8, []int32{6, 4, 5}},
	} {
		if got := ngramLookup(tc.seq, tc.max); !slices.Equal(got, tc.want) {
			t.Errorf("ngramLookup(%v, %d) = %v, want %v", tc.seq, tc.max, got, tc.want)
		}
	}
}

func TestNgramDraftFromEnv(t *testing.T) {
	for v, want := range map[string]int{"": 0, "off": 0, "1": ngramDefaultDraft, "on": ngramDefaultDraft, "4": 4, "99": ngramMaxDraft, "x": 0} {
		t.Setenv("OLLAMA_NGRAM_DRAFT", v)
		if got := ngramDraftFromEnv(); got != want {
			t.Errorf("OLLAMA_NGRAM_DRAFT=%q: %d, want %d", v, got, want)
		}
	}
}

// ngramDecode runs a greedy decode of the fake model with or without prompt
// lookup and returns the streamed content and the number of target forwards.
func ngramDecode(t *mlxtest.T, ngram bool) (string, int) {
	const eos int32 = 7
	predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos, eos: 0, 8: 0, 0: 1}
	r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
	caches, _ := newMTPTestCaches(1)
	r.cache.caches = caches
	// The prompt is already in the cache, so rollback offsets line up.
	prompt := []int32{1, 2, 3, 4, 5, 6, 8, 0}
	caches[0].(*fakeRewindableCache).feed(prompt)
	if ngram {
		r.spec = newNgramSpeculation(r, pipelineSlot, caches, 4)
	}
	session, ch := newMTPTestSession(caches)
	req := request{
		Responses: ch, Tokens: prompt,
		CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
	}
	var d decoder
	if spec := r.spec.open(req, nil); spec != nil {
		spec.committed(mlx.FromValues(prompt, 1, len(prompt)), nil, 0, nil)
		pinDraftLimit(spec, 4)
		d = spec.decoder(mlx.FromValues([]int32{1}, 1), len(prompt), nil)
	} else {
		d = r.pipelinedDecoder(pipelineSlot, nil, caches, mlx.FromValues([]int32{1}, 1, 1), len(prompt), nil, nil)
	}
	if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
		t.Fatalf("decode (ngram %v): %v", ngram, err)
	}
	content, final := collectResponses(ch)
	if !final.Done {
		t.Fatalf("ngram %v: no final response", ngram)
	}
	return content, len(r.Model.(*fakeMTPModel).forwards)
}

func TestNgramDecodeIsLosslessAndSavesForwards(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		plain, plainForwards := ngramDecode(t, false)
		got, forwards := ngramDecode(t, true)
		if got != plain || plain != "23456" {
			t.Fatalf("ngram content %q, plain %q, want 23456 for both", got, plain)
		}
		if forwards >= plainForwards {
			t.Fatalf("prompt lookup used %d target forwards, plain %d: no saving", forwards, plainForwards)
		}
		t.Logf("target forwards: plain %d, prompt lookup %d", plainForwards, forwards)
	})
}

func TestNgramRejectsWrongDraft(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The prompt's continuation after "1 2" is 9, but the model says 3:
		// the proposal is rejected and the output still follows the model.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, 9: 9, 0: 1}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		prompt := []int32{1, 2, 9, 9, 0}
		caches[0].(*fakeRewindableCache).feed(prompt)
		r.spec = newNgramSpeculation(r, pipelineSlot, caches, 4)
		session, ch := newMTPTestSession(caches)
		req := request{Responses: ch, Tokens: prompt, CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}}}
		spec := r.spec.open(req, nil)
		spec.committed(mlx.FromValues(prompt, 1, len(prompt)), nil, 0, nil)
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), len(prompt), nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatal(err)
		}
		if content, _ := collectResponses(ch); content != "234" {
			t.Fatalf("content %q, want 234", content)
		}
	})
}
