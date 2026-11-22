package cmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/inklingweb"
)

// With /web on, a web_search call runs through the server and the model
// continues with the result; the turn keeps every message for the history.
func TestWebChatRunsSearchRound(t *testing.T) {
	var chats []api.ChatRequest
	var searched string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			var req api.ChatRequest
			json.NewDecoder(r.Body).Decode(&req)
			chats = append(chats, req)
			w.Header().Set("Content-Type", "application/x-ndjson")
			resp := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant"}}
			if len(chats) == 1 {
				args := api.NewToolCallFunctionArguments()
				args.Set("query", "ollama latest version")
				resp.Message.Thinking = "I should check."
				resp.Message.ToolCalls = []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: args}}}
			} else {
				resp.Message.Content = "It is 0.40 (see example.com)."
			}
			json.NewEncoder(w).Encode(resp)
		case "/api/inkling/web_search":
			var req inklingweb.SearchRequest
			json.NewDecoder(r.Body).Decode(&req)
			searched = req.Query
			json.NewEncoder(w).Encode(inklingweb.SearchResponse{Results: []inklingweb.Result{{Title: "Release", URL: "https://example.com", Content: "0.40"}}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	cmd := &cobra.Command{}
	cmd.Flags().Bool("verbose", false, "")
	cmd.SetContext(t.Context())
	opts := runOptions{Model: "m", WebTools: true, Messages: []api.Message{{Role: "user", Content: "latest ollama?"}}}
	turn, err := webChat(cmd, opts)
	if err != nil {
		t.Fatal(err)
	}
	if searched != "ollama latest version" {
		t.Fatalf("searched %q", searched)
	}
	if len(chats) != 2 || len(chats[0].Tools) != 2 || len(chats[1].Messages) != 3 {
		t.Fatalf("chat requests: %d, tools %d, second has %d messages", len(chats), len(chats[0].Tools), len(chats[len(chats)-1].Messages))
	}
	if len(turn) != 3 || len(turn[0].ToolCalls) != 1 || turn[0].Thinking == "" ||
		turn[1].Role != "tool" || turn[1].ToolCallID != "call_1" || !strings.Contains(turn[1].Content, "https://example.com") ||
		turn[2].Content != "It is 0.40 (see example.com)." {
		t.Fatalf("turn = %+v", turn)
	}
}

// The last round goes out without tools, so a model that keeps calling them
// still has to answer.
func TestWebChatStopsAfterMaxRounds(t *testing.T) {
	var withTools, calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			var req api.ChatRequest
			json.NewDecoder(r.Body).Decode(&req)
			calls++
			resp := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}
			if len(req.Tools) > 0 {
				withTools++
				args := api.NewToolCallFunctionArguments()
				args.Set("url", "https://example.com")
				resp.Message.Content = ""
				resp.Message.ToolCalls = []api.ToolCall{{Function: api.ToolCallFunction{Name: "web_fetch", Arguments: args}}}
			}
			json.NewEncoder(w).Encode(resp)
		case "/api/inkling/web_fetch":
			json.NewEncoder(w).Encode(inklingweb.Page{URL: "https://example.com", Content: "text"})
		}
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	cmd := &cobra.Command{}
	cmd.Flags().Bool("verbose", false, "")
	cmd.SetContext(t.Context())
	turn, err := webChat(cmd, runOptions{Model: "m", WebTools: true, Messages: []api.Message{{Role: "user", Content: "x"}}})
	if err != nil {
		t.Fatal(err)
	}
	if withTools != maxWebRounds || calls != maxWebRounds+1 || turn[len(turn)-1].Content != "done" {
		t.Fatalf("%d rounds with tools, %d chats, last %+v", withTools, calls, turn[len(turn)-1])
	}
}
