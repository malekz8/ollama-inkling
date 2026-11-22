package server

import (
	"errors"
	"net/http"
	"os"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/inklingweb"
)

// envInklingWeb picks the backend of /api/inkling/web_search and web_fetch:
// duckduckgo (default: no key, fetches run here), ollama (Ollama's cloud web
// search, needs usage credits on the signed-in account) or off.
const envInklingWeb = "OLLAMA_INKLING_WEB"

var inklingWeb = &inklingweb.Client{}

func inklingWebProvider() string {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envInklingWeb))); v {
	case "", "duckduckgo", "ddg":
		return "duckduckgo"
	default:
		return v
	}
}

func inklingWebSetting() api.InklingSetting {
	s := api.InklingSetting{
		Group: "web", Name: envInklingWeb, Value: inklingWebProvider(), Default: "duckduckgo", Source: "default",
		Help: "backend of the web_search/web_fetch tools: duckduckgo (no key), ollama (cloud, needs credits) or off",
	}
	if strings.TrimSpace(os.Getenv(envInklingWeb)) != "" {
		s.Source = "env"
	}
	switch s.Value {
	case "duckduckgo", "ollama", "off":
	default:
		s.Error = envInklingWeb + ": want duckduckgo, ollama or off"
	}
	return s
}

// InklingWebSearchHandler answers POST /api/inkling/web_search
// {"query", "max_results"} with {"results": [{"title", "url", "content"}]}.
func (s *Server) InklingWebSearchHandler(c *gin.Context) {
	switch inklingWebProvider() {
	case "duckduckgo":
	case "ollama":
		s.webExperimentalProxyHandler(c, "/api/web_search", cloudErrWebSearchUnavailable)
		return
	default:
		c.AbortWithStatusJSON(http.StatusServiceUnavailable, gin.H{"error": "web search is off (" + envInklingWeb + ")"})
		return
	}
	var req inklingweb.SearchRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	results, err := inklingWeb.Search(c.Request.Context(), req.Query, req.MaxResults)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, inklingweb.SearchResponse{Results: results})
}

// InklingWebFetchHandler answers POST /api/inkling/web_fetch {"url",
// "max_chars"} with {"title", "url", "content", "links"}. Only public
// addresses are fetched.
func (s *Server) InklingWebFetchHandler(c *gin.Context) {
	switch inklingWebProvider() {
	case "duckduckgo":
	case "ollama":
		s.webExperimentalProxyHandler(c, "/api/web_fetch", cloudErrWebFetchUnavailable)
		return
	default:
		c.AbortWithStatusJSON(http.StatusServiceUnavailable, gin.H{"error": "web fetch is off (" + envInklingWeb + ")"})
		return
	}
	var req inklingweb.FetchRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	page, err := inklingWeb.Fetch(c.Request.Context(), req.URL, req.MaxChars)
	switch {
	case errors.Is(err, inklingweb.ErrBlocked):
		c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": err.Error()})
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": err.Error()})
	default:
		c.JSON(http.StatusOK, page)
	}
}
