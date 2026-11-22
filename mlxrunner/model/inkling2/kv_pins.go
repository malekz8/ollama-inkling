package inkling2

import (
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// Pinned roles for the tiered KV (phase 2): tokens of the chosen chat roles
// (default the system prompt and the user's messages, markers included)
// stay bf16 in the global layers' tiered caches whatever their age. Roles
// are tracked in the model from the chat template's special tokens, one
// state machine per sequence (cache.Pins, shared by its tiered caches).
const (
	envKVPin    = "OLLAMA_INKLING_KV_PIN"     // roles: system,user (default), tool, none
	envKVPinMax = "OLLAMA_INKLING_KV_PIN_MAX" // pinned tokens per sequence at most (8192; 0: no cap)
)

// Chat roles, the pin state machine's states (0: between messages).
const (
	roleNone uint8 = iota
	roleSystem
	roleUser
	roleModel
	roleTool
)

var pinRoleNames = map[string]uint8{"system": roleSystem, "user": roleUser, "tool": roleTool}

// DefaultKVPinMax is the default pin budget per sequence.
const DefaultKVPinMax = 8192

// KVPin selects the pinned roles (zero value: none) and the budget.
type KVPin struct {
	roles uint8 // bit 1<<role
	Max   int
}

// Enabled reports whether any role is pinned.
func (p KVPin) Enabled() bool { return p.roles != 0 }

func (p KVPin) pins(role uint8) bool { return p.roles&(1<<role) != 0 }

// String is "none" or the roles joined by '+', with the budget, e.g.
// "system+user:max8192".
func (p KVPin) String() string {
	if !p.Enabled() {
		return "none"
	}
	var names []string
	for _, r := range []struct {
		name string
		role uint8
	}{{"system", roleSystem}, {"user", roleUser}, {"tool", roleTool}} {
		if p.pins(r.role) {
			names = append(names, r.name)
		}
	}
	return fmt.Sprintf("%s:max%d", strings.Join(names, "+"), p.Max)
}

// ParseKVPin reads a role list ("system,user", "system+user", "tool",
// "none") with a budget (max <= 0: no cap).
func ParseKVPin(spec string, max int) (KVPin, error) {
	p := KVPin{Max: max}
	for _, f := range strings.FieldsFunc(strings.ToLower(spec), func(r rune) bool { return r == ',' || r == '+' || r == ' ' }) {
		if f == "none" || f == "off" {
			continue
		}
		role, ok := pinRoleNames[f]
		if !ok {
			return KVPin{}, fmt.Errorf("kv pin role %q: want system, user, tool or none", f)
		}
		p.roles |= 1 << role
	}
	return p, nil
}

// KVPinFromEnv reads OLLAMA_INKLING_KV_PIN and _PIN_MAX (defaults
// system,user and 8192).
func KVPinFromEnv() (KVPin, error) {
	spec, ok := os.LookupEnv(envKVPin)
	if !ok || strings.TrimSpace(spec) == "" {
		spec = "system,user"
	}
	max := DefaultKVPinMax
	if s := strings.TrimSpace(os.Getenv(envKVPinMax)); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil {
			return KVPin{}, fmt.Errorf("%s=%q: %w", envKVPinMax, s, err)
		}
		max = n
	}
	p, err := ParseKVPin(spec, max)
	if err != nil {
		return KVPin{}, fmt.Errorf("%s: %w", envKVPin, err)
	}
	return p, nil
}

// chatMarkers are the token ids of the chat template's markers
// (model/renderers/inkling2.go): each message segment starts with its role
// marker and ends with <|end_message|>; an assistant turn ends with
// <|content_model_end_sampling|>.
type chatMarkers struct {
	system, user, model, tool, end, endSampling int32
	ok                                          bool
}

func chatMarkersFrom(tok *tokenizer.Tokenizer) chatMarkers {
	if tok == nil {
		return chatMarkers{}
	}
	var mk chatMarkers
	for _, x := range []struct {
		name string
		dst  *int32
	}{
		{"<|message_system|>", &mk.system}, {"<|message_user|>", &mk.user}, {"<|message_model|>", &mk.model},
		{"<|message_tool|>", &mk.tool}, {"<|end_message|>", &mk.end}, {"<|content_model_end_sampling|>", &mk.endSampling},
	} {
		id, ok := tok.GetSpecialToken(x.name)
		if !ok {
			return chatMarkers{}
		}
		*x.dst = id
	}
	mk.ok = true
	return mk
}

// step is the per-token role state machine: a role marker opens its role
// (and belongs to it), <|end_message|> closes the message (and belongs to
// it), <|content_model_end_sampling|> closes an assistant turn; every other
// token takes the open role (none between messages: unpinned).
func (mk chatMarkers) step(pin KVPin) cache.PinStep {
	return func(state uint8, id int32) (uint8, bool) {
		switch id {
		case mk.system:
			state = roleSystem
		case mk.user:
			state = roleUser
		case mk.model:
			state = roleModel
		case mk.tool:
			state = roleTool
		case mk.end:
			return roleNone, pin.pins(state)
		case mk.endSampling:
			return roleNone, false
		}
		return state, pin.pins(state)
	}
}

// SetKVPin sets the pinned roles of new tiered caches.
func (m *targetModel) SetKVPin(p KVPin) { m.kvPin = p }

// KVPin returns the pin setting of new caches.
func (m *targetModel) KVPin() KVPin { return m.kvPin }

// newPins is one sequence's pin set for its tiered caches, nil when pins
// are off or the tokenizer lacks the chat markers.
func (m *targetModel) newPins() *cache.Pins {
	if m.kvTiers == nil || !m.kvPin.Enabled() {
		return nil
	}
	if !m.markers.ok {
		if !m.pinWarned {
			m.pinWarned = true
			slog.Warn("inkling tiered KV: chat markers missing from the tokenizer, no tokens pinned")
		}
		return nil
	}
	return cache.NewPins(m.markers.step(m.kvPin), m.kvPin.Max)
}

// observePins hands each row's token ids of this forward to its pin set
// (through the first global visit's cache) before the caches update.
func (m *targetModel) observePins(b *batch.Batch, caches []cache.Layer) {
	if caches == nil || b.InputIDs == nil || m.kvTiers == nil {
		return
	}
	first := -1
	for i, v := range m.plan {
		if m.Layers[v.layer].Attention.window == 0 {
			first = i
			break
		}
	}
	if first < 0 || len(caches) < (first+1)*numVisitCaches {
		return
	}
	pins := cache.LayerPins(caches[first*numVisitCaches])
	for r, p := range pins {
		if p == nil {
			continue
		}
		n := b.InputIDs.Dim(1)
		if r < len(b.SeqQueryLens) {
			n = int(b.SeqQueryLens[r])
		}
		p.ResolveSettled()
		p.Observe(int(b.SeqOffsets[r]), b.InputIDs.Slice(mlx.Slice(r, r+1), mlx.Slice(0, n)), n)
	}
}
