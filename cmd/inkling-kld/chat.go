package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
)

// chatMessage is one -chat line: an Ollama chat message ({role, content},
// optionally thinking, tool_name, tool_calls) plus "score": true to score
// only the chosen messages of -score-role (if no line sets it, every
// message of that role is scored).
type chatMessage struct {
	api.Message
	Score bool
}

func loadChat(path string) ([]chatMessage, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []chatMessage
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for line := 1; sc.Scan(); line++ {
		text := strings.TrimSpace(sc.Text())
		if text == "" {
			continue
		}
		var m chatMessage
		if err := json.Unmarshal([]byte(text), &m.Message); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		var extra struct {
			Score bool `json:"score"`
		}
		if err := json.Unmarshal([]byte(text), &extra); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		m.Score = extra.Score
		out = append(out, m)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s: no messages", path)
	}
	return out, nil
}

// encoder is the tokenizer's encode with the runner's BOS rule.
type encoder func(string) []int32

// renderChat renders the messages with Ollama's Inkling 2 renderer into one
// token stream and returns each message's token span [start, end). Spans
// come from rendering each prefix of the conversation: every rendered
// segment starts with a special token, so the tokens of a prefix are a
// prefix of the whole conversation's tokens (checked).
func renderChat(msgs []chatMessage, encode encoder) (ids []int32, spans [][2]int, err error) {
	plain := make([]api.Message, len(msgs))
	for i, m := range msgs {
		plain[i] = m.Message
	}
	full, err := renderers.RenderWithRenderer("inkling2", plain, nil, nil)
	if err != nil {
		return nil, nil, err
	}
	ids = encode(full)
	prev := 0
	for k := range msgs {
		prefix, err := renderers.RenderWithRenderer("inkling2", plain[:k+1], nil, nil)
		if err != nil {
			return nil, nil, err
		}
		if !strings.HasPrefix(full, prefix) {
			return nil, nil, fmt.Errorf("message %d: the rendered prefix is not a prefix of the conversation", k)
		}
		p := encode(prefix)
		if len(p) > len(ids) || len(p) < prev {
			return nil, nil, fmt.Errorf("message %d: prefix tokens out of order", k)
		}
		for i := range p {
			if p[i] != ids[i] {
				return nil, nil, fmt.Errorf("message %d: prefix tokens differ from the conversation's at %d", k, i)
			}
		}
		spans = append(spans, [2]int{prev, len(p)})
		prev = len(p)
	}
	return ids, spans, nil
}

// chatScoreRanges returns the decode steps that predict the tokens of the
// scored messages: for a message spanning [a, b), positions [a, b-1) (their
// next tokens: everything after its role marker, end markers included).
func chatScoreRanges(msgs []chatMessage, spans [][2]int, role string) [][2]int {
	marked := false
	for _, m := range msgs {
		marked = marked || m.Score
	}
	var out [][2]int
	for k, m := range msgs {
		if m.Role != role || (marked && !m.Score) || spans[k][1]-spans[k][0] < 2 {
			continue
		}
		r := [2]int{spans[k][0], spans[k][1] - 1}
		if n := len(out); n > 0 && out[n-1][1] >= r[0] {
			out[n-1][1] = r[1]
			continue
		}
		out = append(out, r)
	}
	return out
}
