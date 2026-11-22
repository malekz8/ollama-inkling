package main

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// fakeEncode splits at the special tokens (one id each, from 1000) and
// gives every other byte its own id, as the tokenizer splits at special
// tokens first.
func fakeEncode(s string) []int32 {
	special := regexp.MustCompile(`<\|[a-z_0-9]+\|>`)
	ids := map[string]int32{}
	var out []int32
	prev := 0
	for _, m := range special.FindAllStringIndex(s, -1) {
		for _, b := range []byte(s[prev:m[0]]) {
			out = append(out, int32(b))
		}
		name := s[m[0]:m[1]]
		if _, ok := ids[name]; !ok {
			ids[name] = int32(1000 + len(name))
		}
		out = append(out, ids[name])
		prev = m[1]
	}
	for _, b := range []byte(s[prev:]) {
		out = append(out, int32(b))
	}
	return out
}

func TestRenderChatSpans(t *testing.T) {
	path := filepath.Join(t.TempDir(), "chat.jsonl")
	lines := `{"role":"system","content":"Rules."}
{"role":"user","content":"Facts: code 7."}
{"role":"assistant","content":"Noted."}
{"role":"tool","tool_name":"read","content":"file text"}

{"role":"user","content":"Code?"}
{"role":"assistant","content":"7.","score":true}
`
	if err := os.WriteFile(path, []byte(lines), 0o644); err != nil {
		t.Fatal(err)
	}
	msgs, err := loadChat(path)
	if err != nil || len(msgs) != 6 || msgs[3].ToolName != "read" || !msgs[5].Score || msgs[2].Score {
		t.Fatalf("load: %+v %v", msgs, err)
	}
	ids, spans, err := renderChat(msgs, fakeEncode)
	if err != nil {
		t.Fatal(err)
	}
	if spans[0][0] != 0 || spans[5][1] != len(ids) {
		t.Fatalf("spans %v of %d tokens", spans, len(ids))
	}
	for k := 1; k < len(spans); k++ {
		if spans[k][0] != spans[k-1][1] {
			t.Fatalf("spans %v not contiguous", spans)
		}
	}
	user := fakeEncode("<|message_user|>")[0]
	if ids[spans[1][0]] != user || ids[spans[4][0]] != user {
		t.Fatalf("user spans do not start with the user marker")
	}
	// Only the marked answer: positions predicting its tokens after the marker.
	if got := chatScoreRanges(msgs, spans, "assistant"); !slices.Equal(got, [][2]int{{spans[5][0], spans[5][1] - 1}}) {
		t.Fatalf("score ranges %v (spans %v)", got, spans)
	}
	msgs[5].Score = false
	if got := chatScoreRanges(msgs, spans, "assistant"); len(got) != 2 {
		t.Fatalf("all assistant messages: %v", got)
	}
}

func TestParseKVPins(t *testing.T) {
	t.Setenv("OLLAMA_INKLING_KV_PIN", "")
	t.Setenv("OLLAMA_INKLING_KV_PIN_MAX", "")
	kvs, err := parseKV(options{kv: "bf16,tiered", kvPin: "none,system+user", kvPinMax: 500,
		kvRecent: -1, kvQ8: -1, kvQ4: -1, kvFloor: 3, kvBlock: -1, kvGroup: -1})
	if err != nil || len(kvs) != 3 {
		t.Fatalf("%v %v", kvs, err)
	}
	if kvs[0].String() != "bf16" || kvs[1].Pin.Enabled() || kvs[2].String() != "tiered:r256:q8@4096:q4@12288:f3:b64:g64:pin=system+user:max500" {
		t.Fatalf("%s, %s, %s", kvs[0], kvs[1], kvs[2])
	}
}

// INKLING_TOKENIZER_DIR=<model dir> renders runs/chat_eval.jsonl with the real
// tokenizer (tokenizer files only, no weights) and reports its layout.
func TestChatEvalWithTokenizer(t *testing.T) {
	dir := os.Getenv("INKLING_TOKENIZER_DIR")
	if dir == "" {
		t.Skip("INKLING_TOKENIZER_DIR not set")
	}
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil && name != "generation_config.json" {
			t.Fatal(err)
		}
		return b
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(read("tokenizer.json"), &tokenizer.TokenizerConfig{
		ConfigJSON: read("config.json"), GenerationConfigJSON: read("generation_config.json"), TokenizerConfigJSON: read("tokenizer_config.json"),
	})
	if err != nil {
		t.Fatal(err)
	}
	msgs, err := loadChat("../../runs/chat_eval.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	ids, spans, err := renderChat(msgs, func(s string) []int32 { return tok.Encode(s, tok.AddBOS()) })
	if err != nil {
		t.Fatal(err)
	}
	roles := map[string]int{}
	for k, m := range msgs {
		roles[m.Role] += spans[k][1] - spans[k][0]
	}
	ranges := chatScoreRanges(msgs, spans, "assistant")
	t.Logf("%d tokens, by role %v; system ends %d, early user [%d, %d); scored %v", len(ids), roles, spans[0][1], spans[1][0], spans[1][1], ranges)
	user, _ := tok.GetSpecialToken("<|message_user|>")
	if ids[spans[1][0]] != user {
		t.Fatalf("early user span starts with %d, want the user marker %d", ids[spans[1][0]], user)
	}
}
