package sample

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// ThinkBias adds Bias to the logits of Tokens only while a sequence is inside
// a thinking block: after an Open token and before the next Close token.
// Outside thinking the logits are untouched, so answers with thinking off are
// byte-identical to an unbiased run.
//
// The gate is a lazy [1,1] float32 per slot (1 inside thinking, 0 outside),
// so it never forces a device sync: sampled tokens advance it on the device,
// committed speculative tokens advance it on the host, and verification rows
// get their own gates from a short scan over the draft chain. Speculative
// decoding therefore samples from exactly the biased target distribution.
type ThinkBias struct {
	Open   []int32
	Close  []int32
	Tokens []int32
	Bias   float32
}

func (t *ThinkBias) enabled() bool {
	return t != nil && t.Bias != 0 && len(t.Tokens) != 0 && len(t.Open) != 0
}

// After returns the gate after ids, starting from inside.
func (t *ThinkBias) After(inside bool, ids []int32) bool {
	for _, id := range ids {
		switch {
		case slices.Contains(t.Open, id):
			inside = true
		case slices.Contains(t.Close, id):
			inside = false
		}
	}
	return inside
}

// String is a short log form.
func (t *ThinkBias) String() string {
	if !t.enabled() {
		return "off"
	}
	return fmt.Sprintf("%d tokens @ %+g inside thinking", len(t.Tokens), t.Bias)
}

// SetThinkBias installs the think-only bias for slots added afterwards
// (nil or zero bias: off). It survives Free.
func (s *Sampler) SetThinkBias(t *ThinkBias) {
	if !t.enabled() {
		t = nil
	}
	s.think = t
	if s.thinkVec != nil {
		s.scope.Discard(s.thinkVec)
		s.thinkVec = nil
	}
	if s.thinkOpen != nil {
		s.scope.Discard(s.thinkOpen, s.thinkClose)
		s.thinkOpen, s.thinkClose = nil, nil
	}
	if t == nil {
		return
	}
	s.thinkOpen = mlx.NewArrayInt32(t.Open, []int32{1, int32(len(t.Open))})
	closeIDs := t.Close
	if len(closeIDs) == 0 {
		closeIDs = []int32{-1}
	}
	s.thinkClose = mlx.NewArrayInt32(closeIDs, []int32{1, int32(len(closeIDs))})
	s.scope.Attach(s.thinkOpen, s.thinkClose)
}

// ThinkBias returns the installed bias (nil: off).
func (s *Sampler) ThinkBias() *ThinkBias { return s.think }

func gateValue(inside bool) float32 {
	if inside {
		return 1
	}
	return 0
}

// newThinkGate seeds a slot's gate from its prompt.
func (s *Sampler) newThinkGate(prior []int32) *mlx.Array {
	if s.think == nil {
		return nil
	}
	g := mlx.FromValues([]float32{gateValue(s.think.After(false, prior))}, 1, 1)
	s.scope.Attach(g)
	return g
}

// thinkVector is the [1,V] bias row for logits of width vocab, cached.
func (s *Sampler) thinkVector(vocab int) *mlx.Array {
	if s.thinkVec != nil && s.thinkVec.Dim(1) == vocab {
		return s.thinkVec
	}
	if s.thinkVec != nil {
		s.scope.Discard(s.thinkVec)
	}
	ids := make([]int32, 0, len(s.think.Tokens))
	for _, id := range s.think.Tokens {
		if id >= 0 && int(id) < vocab {
			ids = append(ids, id)
		}
	}
	vals := make([]float32, len(ids))
	for i := range vals {
		vals[i] = s.think.Bias
	}
	v := mlx.Zeros(mlx.DTypeFloat32, 1, vocab)
	if len(ids) != 0 {
		v = v.PutAlongAxis(mlx.NewArrayInt32(ids, []int32{1, int32(len(ids))}),
			mlx.FromValues(vals, 1, len(ids)), -1)
	}
	s.scope.Attach(v)
	s.thinkVec = v
	return v
}

// thinkStep advances gates [R,1] by tokens (any shape with R elements).
func (s *Sampler) thinkStep(gates, tokens *mlx.Array) *mlx.Array {
	t := tokens.AsType(mlx.DTypeInt32).Reshape(-1, 1)
	open := t.Equal(s.thinkOpen).AsType(mlx.DTypeFloat32).MaxAxis(-1, true).Greater(mlx.FromValue(float32(0)))
	closed := t.Equal(s.thinkClose).AsType(mlx.DTypeFloat32).MaxAxis(-1, true).Greater(mlx.FromValue(float32(0)))
	one := mlx.FromValue(float32(1))
	zero := mlx.FromValue(float32(0))
	return mlx.Where(open, one, mlx.Where(closed, zero, gates))
}

// advanceThink moves each slot's gate past its sampled token (token [B]).
func (s *Sampler) advanceThink(slots []*slotState, token *mlx.Array) {
	if s.think == nil {
		return
	}
	gates := s.slotGates(slots)
	if gates == nil {
		return
	}
	next := s.thinkStep(gates, token)
	for i, slot := range slots {
		if slot.thinking != nil {
			slot.thinking.Set(next.Slice(mlx.Slice(i, i+1), mlx.Slice()))
		}
	}
}

// slotGates stacks the slots' gates to [B,1] (nil when the bias is off).
func (s *Sampler) slotGates(slots []*slotState) *mlx.Array {
	if s.think == nil {
		return nil
	}
	gates := make([]*mlx.Array, len(slots))
	for i, slot := range slots {
		if slot.thinking == nil {
			gates[i] = mlx.Zeros(mlx.DTypeFloat32, 1, 1)
		} else {
			gates[i] = slot.thinking
		}
	}
	if len(gates) == 1 {
		return gates[0]
	}
	return mlx.Concatenate(gates, 0)
}

// chainGates is the [rows,1] gate of verification rows aligned to the end of
// a draft chain: row i sees draftTokens[:draftCount-rows+1+i].
func (s *Sampler) chainGates(slot *slotState, draftTokens *mlx.Array, rows int) *mlx.Array {
	if s.think == nil || slot.thinking == nil {
		return nil
	}
	draftCount := 0
	if draftTokens != nil {
		draftCount = draftTokens.Dim(1)
	}
	states := make([]*mlx.Array, draftCount+1)
	states[0] = slot.thinking
	for j := range draftCount {
		states[j+1] = s.thinkStep(states[j], draftTokens.Slice(mlx.Slice(), mlx.Slice(j, j+1)))
	}
	out := make([]*mlx.Array, rows)
	for i := range rows {
		out[i] = states[max(0, draftCount-rows+1+i)]
	}
	if rows == 1 {
		return out[0]
	}
	return mlx.Concatenate(out, 0)
}

// commitThink moves a slot's gate past accepted tokens on the host.
func (s *Sampler) commitThink(slot *slotState, tokens []int32) {
	if s.think == nil || slot.thinking == nil {
		return
	}
	last := -1
	for i, id := range tokens {
		if slices.Contains(s.think.Open, id) || slices.Contains(s.think.Close, id) {
			last = i
		}
	}
	if last < 0 {
		return
	}
	inside := s.think.After(false, tokens[last:last+1])
	slot.thinking.Set(mlx.FromValues([]float32{gateValue(inside)}, 1, 1))
}

// applyThink adds gate*bias to scores ([R,V]); gate is [R,1] or nil.
func (s *Sampler) applyThink(gate, scores *mlx.Array) *mlx.Array {
	if gate == nil || s.think == nil {
		return scores
	}
	vec := s.thinkVector(scores.Dim(scores.NumDims() - 1))
	bias := gate.Multiply(vec)
	if scores.DType() != mlx.DTypeFloat32 {
		return scores.AsType(mlx.DTypeFloat32).Add(bias)
	}
	return scores.Add(bias)
}
