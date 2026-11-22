package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/inklingweb"
	"github.com/ollama/ollama/readline"
)

// maxWebRounds caps the search/fetch rounds of one answer; the last round
// is sent without tools so the model has to answer.
const maxWebRounds = 4

// webChat runs one turn. With /web on it runs the model's web_search and
// web_fetch calls through the server and lets the model continue, and
// returns every message of the turn (assistant, tool results, final answer)
// for the session history.
func webChat(cmd *cobra.Command, opts runOptions) ([]api.Message, error) {
	var turn []api.Message
	for round := 0; ; round++ {
		if round == maxWebRounds {
			opts.WebTools = false
		}
		assistant, err := chat(cmd, opts)
		if err != nil || assistant == nil {
			return turn, err
		}
		turn = append(turn, *assistant)
		if !opts.WebTools || len(assistant.ToolCalls) == 0 {
			return turn, nil
		}
		results := make([]api.Message, 0, len(assistant.ToolCalls))
		for _, call := range assistant.ToolCalls {
			results = append(results, runWebTool(cmd.Context(), call))
		}
		turn = append(turn, results...)
		opts.Messages = append(append(opts.Messages, *assistant), results...)
	}
}

func renderWebToolCalls(calls []api.ToolCall) string {
	var b strings.Builder
	for _, call := range calls {
		arg := inklingweb.ArgString(&call.Function.Arguments, "query")
		if call.Function.Name == inklingweb.FetchTool {
			arg = inklingweb.ArgString(&call.Function.Arguments, "url")
		}
		fmt.Fprintf(&b, "%s  [%s] %s%s\n", readline.ColorGrey, call.Function.Name, arg, readline.ColorDefault)
	}
	return b.String()
}

// runWebTool executes one call and returns the tool message; failures are
// reported to the model as the tool's result.
func runWebTool(ctx context.Context, call api.ToolCall) api.Message {
	msg := api.Message{Role: "tool", ToolName: call.Function.Name, ToolCallID: call.ID}
	args := &call.Function.Arguments
	var err error
	switch call.Function.Name {
	case inklingweb.SearchTool:
		query := inklingweb.ArgString(args, "query")
		var resp inklingweb.SearchResponse
		err = postInklingWeb(ctx, "/api/inkling/web_search", inklingweb.SearchRequest{Query: query, MaxResults: inklingweb.ArgInt(args, "max_results")}, &resp)
		if err == nil {
			msg.Content = inklingweb.FormatResults(query, resp.Results)
			fmt.Fprintf(os.Stderr, "%s  -> %d results%s\n", readline.ColorGrey, len(resp.Results), readline.ColorDefault)
		}
	case inklingweb.FetchTool:
		var page inklingweb.Page
		err = postInklingWeb(ctx, "/api/inkling/web_fetch", inklingweb.FetchRequest{URL: inklingweb.ArgString(args, "url")}, &page)
		if err == nil {
			msg.Content = inklingweb.FormatPage(page)
			fmt.Fprintf(os.Stderr, "%s  -> %d characters%s\n", readline.ColorGrey, len([]rune(page.Content)), readline.ColorDefault)
		}
	default:
		err = fmt.Errorf("unknown tool %q; only %s and %s are available", call.Function.Name, inklingweb.SearchTool, inklingweb.FetchTool)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s  -> error: %v%s\n", readline.ColorGrey, err, readline.ColorDefault)
		msg.Content = "Error: " + err.Error()
	}
	return msg
}

func postInklingWeb(ctx context.Context, path string, body, out any) error {
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, envconfig.Host().String()+path, bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		var e struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(payload, &e) == nil && e.Error != "" {
			return fmt.Errorf("%s", e.Error)
		}
		return fmt.Errorf("%s: %s", path, resp.Status)
	}
	return json.Unmarshal(payload, out)
}
