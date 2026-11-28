package mlxrunner

import (
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// Prompt-lookup drafting (OLLAMA_NGRAM_DRAFT) for models that ship no draft
// head. The drafter looks for the latest earlier occurrence of the stream's
// last n tokens (n from ngramMaxN down to ngramMinN) and proposes the tokens
// that followed it. Proposals are one-hot, so verification is the usual
// speculative check against the target: lossless under greedy decoding and
// distribution-preserving under sampling. It pays off on tasks that copy from
// their context (extraction, reformatting, rewriting) and costs one verify
// forward per proposal elsewhere, which the depth controller learns to avoid.
//
// OLLAMA_NGRAM_DRAFT: "" / "0" / "off" disables it; "1" / "on" drafts up to
// ngramDefaultDraft tokens; a number N drafts up to N.

const (
	ngramMinN         = 2
	ngramMaxN         = 4
	ngramDefaultDraft = 6
	ngramMaxDraft     = 16
	// ngramWindow bounds the history scanned per proposal.
	ngramWindow = 16384
)

func ngramDraftFromEnv() int {
	v := strings.TrimSpace(strings.ToLower(os.Getenv("OLLAMA_NGRAM_DRAFT")))
	switch v {
	case "", "0", "off", "false", "no":
		return 0
	case "1", "on", "true", "yes":
		return ngramDefaultDraft
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return 0
	}
	return min(n, ngramMaxDraft)
}

// newSlotSpeculation builds a slot's speculation: the checkpoint's draft head
// when it ships one, else prompt lookup when OLLAMA_NGRAM_DRAFT asks for it,
// else nil (plain decoding).
func newSlotSpeculation(r *Runner, slotID int, draft model.DraftModel, targets, draftKV []cache.Cache) *speculation {
	if s := newSpeculation(r, slotID, draft, targets, draftKV); s != nil {
		return s
	}
	if n := ngramDraftFromEnv(); n > 0 {
		return newNgramSpeculation(r, slotID, targets, n)
	}
	return nil
}

func newNgramSpeculation(r *Runner, slotID int, targets []cache.Cache, maxDraft int) *speculation {
	s := &speculation{r: r, slotID: slotID, targets: targets, depth: newDepthController()}
	s.drafter = &ngramDrafter{maxDraft: maxDraft}
	s.depth.drafterLimit = s.drafter.draftLimit()
	return s
}

type ngramDrafter struct {
	maxDraft int
}

func (d *ngramDrafter) draftLimit() int { return d.maxDraft }

func (d *ngramDrafter) open(layout []any) draftSession { return &ngramSession{d: d} }

// ngramSession keeps the request's committed token stream on the host.
type ngramSession struct {
	d    *ngramDrafter
	hist []int32
}

func (s *ngramSession) committed(tokens, _ *mlx.Array, position int, _ []batch.MediaItem) {
	if tokens == nil || position < 0 {
		return
	}
	vals := tokens.AsType(mlx.DTypeInt32).Ints()
	if position > len(s.hist) {
		// A gap (should not happen): pad with ids no pattern matches.
		for len(s.hist) < position {
			s.hist = append(s.hist, -1)
		}
	}
	// Rewinds (rejected drafts, cache restores) rewrite the stream from position.
	s.hist = append(s.hist[:position], vals...)
}

func (s *ngramSession) settle(*mlx.Array) {}

func (s *ngramSession) close() { s.hist = nil }

func (s *ngramSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	maxTokens = min(maxTokens, s.d.maxDraft)
	if maxTokens <= 0 || current == nil {
		return nil
	}
	cur := current.AsType(mlx.DTypeInt32).Ints()
	if len(cur) != 1 {
		return nil // one sequence per session
	}
	draft := ngramLookup(append(s.hist, cur[0]), maxTokens)
	if len(draft) == 0 {
		return nil
	}
	var out *draftCandidates
	mlx.ScopedArrays(func() []*mlx.Array {
		ones := make([]float32, len(draft))
		for i := range ones {
			ones[i] = 1
		}
		out = &draftCandidates{
			tokens: mlx.FromValues(draft, 1, len(draft)),
			dist: sampler.Distribution{
				IDs:   mlx.FromValues(draft, len(draft), 1),
				Probs: mlx.FromValues(ones, len(draft), 1),
			},
		}
		return out.Arrays()
	})
	return out
}

// ngramLookup returns up to maxTokens tokens that followed the latest earlier
// occurrence of seq's last n tokens, trying the longest n first.
func ngramLookup(seq []int32, maxTokens int) []int32 {
	end := len(seq)
	lo := max(0, end-ngramWindow)
	for n := ngramMaxN; n >= ngramMinN; n-- {
		if end-lo <= n {
			continue
		}
		pat := seq[end-n:]
		// Latest match first; the match must end before the pattern itself.
		for i := end - n - 1; i >= lo; i-- {
			if seq[i] != pat[0] {
				continue
			}
			ok := true
			for j := 1; j < n; j++ {
				if seq[i+j] != pat[j] {
					ok = false
					break
				}
			}
			if !ok {
				continue
			}
			start := i + n
			stop := min(start+maxTokens, end)
			if stop > start {
				out := make([]int32, stop-start)
				copy(out, seq[start:stop])
				return out
			}
		}
	}
	return nil
}
