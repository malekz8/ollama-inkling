package inkling2

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// realTokenizer loads the Inkling tokenizer from a local checkpoint
// (OLLAMA_INKLING_TEST_MODEL, default ~/models/Inkling-2-Mini-oQ2.5e-mtp).
func realTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	dir := os.Getenv("OLLAMA_INKLING_TEST_MODEL")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, "models", "Inkling-2-Mini-oQ2.5e-mtp")
	}
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Skipf("no local Inkling tokenizer: %v", err)
	}
	cfg, _ := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	tok, err := tokenizer.LoadFromBytesWithConfig(data, &tokenizer.TokenizerConfig{TokenizerConfigJSON: cfg})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestThinkBiasInklingVocab(t *testing.T) {
	tok := realTokenizer(t)
	tb, skipped := buildThinkBias(tok, thinkBiasConfig{Bias: -2})
	if tb == nil {
		t.Fatal("no think bias")
	}
	// 40 of the 49 paper markers are single Inkling tokens.
	if len(tb.Tokens) != 40 {
		t.Errorf("paper markers: %d tokens (skipped %v), want 40", len(tb.Tokens), skipped)
	}
	if !slices.Equal(tb.Open, []int32{200008}) {
		t.Errorf("open = %v, want <|content_thinking|> 200008", tb.Open)
	}
	for _, id := range []int32{200010, 200004, 200006, 200000, 200001, 200002, 200003} {
		if !slices.Contains(tb.Close, id) {
			t.Errorf("close set %v lacks %d", tb.Close, id)
		}
	}
	for _, id := range tb.Tokens {
		if id >= 199998 {
			t.Errorf("special token %d among the markers", id)
		}
	}

	line, _ := buildThinkBias(tok, thinkBiasConfig{Bias: -2, LineStart: true})
	if n := len(line.Tokens) - len(tb.Tokens); n != 6 {
		t.Errorf("line-start markers added %d tokens, want 6 (Alternatively is two tokens)", n)
	}
	if wait := tok.Encode("Wait", false); len(wait) != 1 || !slices.Contains(line.Tokens, wait[0]) {
		t.Errorf("line-start Wait %v missing from %v", wait, line.Tokens)
	}

	if off, _ := buildThinkBias(tok, thinkBiasConfig{}); off != nil {
		t.Error("zero bias should turn the penalties off")
	}
}

func TestThinkBiasEnv(t *testing.T) {
	for _, c := range []struct {
		bias, markers string
		want          thinkBiasConfig
		err           bool
	}{
		{"", "", thinkBiasConfig{Bias: -2, LineStart: true}, false},
		{"-3.5", "paper", thinkBiasConfig{Bias: -3.5}, false},
		{"off", "", thinkBiasConfig{LineStart: true}, false},
		{"0", "", thinkBiasConfig{LineStart: true}, false},
		{"x", "", thinkBiasConfig{}, true},
		{"", "all", thinkBiasConfig{}, true},
	} {
		t.Setenv(envThinkBias, c.bias)
		t.Setenv(envThinkMarkers, c.markers)
		got, err := thinkBiasFromEnv()
		if (err != nil) != c.err || (!c.err && got != c.want) {
			t.Errorf("bias %q markers %q: %+v, %v; want %+v (err %v)", c.bias, c.markers, got, err, c.want, c.err)
		}
	}
}
