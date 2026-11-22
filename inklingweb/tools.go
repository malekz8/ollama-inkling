package inklingweb

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	SearchTool = "web_search"
	FetchTool  = "web_fetch"
)

// Tools are the definitions clients offer the model. The descriptions carry
// the usage hint, so no system prompt is needed.
func Tools() api.Tools {
	search := api.ToolFunctionParameters{Type: "object", Required: []string{"query"}, Properties: api.NewToolPropertiesMap()}
	search.Properties.Set("query", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "search terms"})
	search.Properties.Set("max_results", api.ToolProperty{Type: api.PropertyType{"integer"}, Description: fmt.Sprintf("number of results, 1-%d (default %d)", MaxResults, DefaultResults)})
	fetch := api.ToolFunctionParameters{Type: "object", Required: []string{"url"}, Properties: api.NewToolPropertiesMap()}
	fetch.Properties.Set("url", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "http(s) URL of a public page"})
	return api.Tools{
		{Type: "function", Function: api.ToolFunction{
			Name: SearchTool,
			Description: "Search the web. Use it for facts you are not sure of, recent events, versions, prices, " +
				"documentation and anything that may have changed since your training. Returns titles, URLs and snippets; " +
				"cite the URLs you rely on.",
			Parameters: search,
		}},
		{Type: "function", Function: api.ToolFunction{
			Name:        FetchTool,
			Description: "Read a web page (for example a search result) as plain text, to check details the snippet leaves out.",
			Parameters:  fetch,
		}},
	}
}

// IsTool reports whether a tool call is one of the web tools.
func IsTool(name string) bool { return name == SearchTool || name == FetchTool }

// FormatResults renders search results as the tool message the model reads.
func FormatResults(query string, results []Result) string {
	if len(results) == 0 {
		return fmt.Sprintf("No results for %q.", query)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Results for %q:\n", query)
	for i, r := range results {
		fmt.Fprintf(&b, "\n%d. %s\n%s\n", i+1, r.Title, r.URL)
		if r.Content != "" {
			fmt.Fprintf(&b, "%s\n", r.Content)
		}
	}
	return b.String()
}

// FormatPage renders a fetched page as the tool message the model reads.
func FormatPage(p Page) string {
	var b strings.Builder
	if p.Title != "" {
		fmt.Fprintf(&b, "Title: %s\n", p.Title)
	}
	fmt.Fprintf(&b, "URL: %s\n\n%s", p.URL, p.Content)
	if p.Truncated {
		b.WriteString("\n\n[page truncated]")
	}
	return b.String()
}

// SearchRequest and FetchRequest are the bodies of POST /api/inkling/web_search
// and /api/inkling/web_fetch.
type SearchRequest struct {
	Query      string `json:"query"`
	MaxResults int    `json:"max_results,omitempty"`
}

type FetchRequest struct {
	URL      string `json:"url"`
	MaxChars int    `json:"max_chars,omitempty"`
}

type SearchResponse struct {
	Results []Result `json:"results"`
}

// ArgString reads a string argument of a tool call.
func ArgString(args *api.ToolCallFunctionArguments, key string) string {
	v, _ := args.Get(key)
	switch t := v.(type) {
	case string:
		return t
	case nil:
		return ""
	default:
		data, _ := json.Marshal(t)
		return strings.Trim(string(data), `"`)
	}
}

// ArgInt reads an integer argument of a tool call (0 when absent).
func ArgInt(args *api.ToolCallFunctionArguments, key string) int {
	v, _ := args.Get(key)
	switch t := v.(type) {
	case float64:
		return int(t)
	case int:
		return t
	case json.Number:
		n, _ := t.Int64()
		return int(n)
	case string:
		var n int
		fmt.Sscan(t, &n)
		return n
	}
	return 0
}
