package inkling2

import (
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// Thinking-only penalties: the overthinking markers of the qwenara studio
// (the same 49 words its MLX and llama.cpp servers use) get a logit bias, but
// only while the model is inside a <|content_thinking|> segment. Answers,
// tool calls and runs with thinking off are untouched.
const (
	envThinkBias    = "OLLAMA_INKLING_THINK_BIAS"    // bias (default -2); 0 or off disables
	envThinkMarkers = "OLLAMA_INKLING_THINK_MARKERS" // paper | paper+line (default)
)

// DefaultThinkBias is the default think-only marker bias.
const DefaultThinkBias = -2

// thinkMarkers are the paper's 49 overthinking markers. Words that are not a
// single token in this vocabulary are skipped (9 of them for Inkling).
var thinkMarkers = []string{
	" perhaps", " maybe", " wait", " Wait", " actually", " hold", " Hmm", " hmm", " Alternatively",
	" alternatively", " However", " however", " instead", " Instead", " But", " but", " though",
	" although", " yet", " rather", " unless", " otherwise", " nonetheless", " nevertheless",
	" regardless", " still", " anyway", " Or", " or", " either", " whether", " uncertain", " unsure",
	" possibly", " might", " could", " another", " different", " reconsider", " rethink", " backtrack",
	" retry", " revisit", " doubt", " confused", " wrong", " mistake", " error", " incorrect",
}

// lineStartMarkers are hesitation words at the start of a line (no leading
// space), where looped reasoning models tend to second-guess.
var lineStartMarkers = []string{"Wait", "Hmm", "Hmmm", "Actually", "Maybe", "Perhaps", "Alternatively"}

// thinkBiasConfig is the parsed environment.
type thinkBiasConfig struct {
	Bias      float32
	LineStart bool
}

func thinkBiasFromEnv() (thinkBiasConfig, error) {
	cfg := thinkBiasConfig{Bias: DefaultThinkBias, LineStart: true}
	if s := strings.TrimSpace(os.Getenv(envThinkBias)); s != "" {
		if strings.EqualFold(s, "off") {
			cfg.Bias = 0
		} else {
			v, err := strconv.ParseFloat(s, 32)
			if err != nil {
				return cfg, fmt.Errorf("%s=%q: %w", envThinkBias, s, err)
			}
			cfg.Bias = float32(v)
		}
	}
	switch s := strings.ToLower(strings.TrimSpace(os.Getenv(envThinkMarkers))); s {
	case "", "paper+line":
	case "paper":
		cfg.LineStart = false
	default:
		return cfg, fmt.Errorf("%s=%q: want paper or paper+line", envThinkMarkers, s)
	}
	return cfg, nil
}

// buildThinkBias resolves the markers and the thinking segment's open and
// close tokens against tok (nil when off or the tokenizer lacks them).
func buildThinkBias(tok *tokenizer.Tokenizer, cfg thinkBiasConfig) (*sample.ThinkBias, []string) {
	if tok == nil || cfg.Bias == 0 {
		return nil, nil
	}
	open, ok := tok.GetSpecialToken("<|content_thinking|>")
	if !ok {
		return nil, nil
	}
	var closeIDs []int32
	for _, name := range []string{
		"<|end_message|>", "<|content_text|>", "<|content_model_end_sampling|>",
		"<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>",
	} {
		if id, ok := tok.GetSpecialToken(name); ok {
			closeIDs = append(closeIDs, id)
		}
	}
	words := thinkMarkers
	if cfg.LineStart {
		words = append(append([]string(nil), thinkMarkers...), lineStartMarkers...)
	}
	var ids []int32
	var skipped []string
	seen := map[int32]bool{}
	for _, w := range words {
		enc := tok.Encode(w, false)
		if len(enc) != 1 {
			skipped = append(skipped, w)
			continue
		}
		if !seen[enc[0]] {
			seen[enc[0]] = true
			ids = append(ids, enc[0])
		}
	}
	return &sample.ThinkBias{Open: []int32{open}, Close: closeIDs, Tokens: ids, Bias: cfg.Bias}, skipped
}

// ThinkBias is the runner hook: the think-only marker bias for this model's
// sampler (nil: off).
func (m *targetModel) ThinkBias() *sample.ThinkBias {
	cfg, err := thinkBiasFromEnv()
	if err != nil {
		slog.Warn("inkling think bias disabled", "error", err)
		return nil
	}
	tb, skipped := buildThinkBias(m.tok, cfg)
	if tb == nil {
		slog.Info("inkling think bias off")
		return nil
	}
	slog.Info("inkling think bias", "tokens", len(tb.Tokens), "bias", tb.Bias, "line_start", cfg.LineStart,
		"skipped", strings.Join(skipped, ","))
	return tb
}
