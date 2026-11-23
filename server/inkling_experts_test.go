package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

// Without a loaded Inkling model the feed answers {"available": false}.
func TestInklingExpertsHandlerNoModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := &Server{sched: &Scheduler{loaded: map[string]*runnerRef{}}}
	r := gin.New()
	r.GET("/api/inkling/experts", s.InklingExpertsHandler)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/inkling/experts?since=3", nil))
	var resp api.InklingExpertsResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil || w.Code != http.StatusOK {
		t.Fatalf("status %d body %s: %v", w.Code, w.Body, err)
	}
	if resp.Available || resp.Note == "" {
		t.Fatalf("%+v", resp)
	}
}

// The proxy passes since, limit and resident on and decodes the runner's
// reply; a runner without the route (404) is an error the handler skips.
func TestFetchExpertFeed(t *testing.T) {
	var got url.Values
	runner := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/inkling/experts" {
			http.NotFound(w, r)
			return
		}
		got = r.URL.Query()
		json.NewEncoder(w).Encode(api.InklingExpertsResponse{Available: true, Forward: 9, Records: []api.InklingExpertRecord{{Forward: 9, IDs: []int{1, 2}}}})
	}))
	defer runner.Close()
	u, _ := url.Parse(runner.URL)
	port, _ := strconv.Atoi(u.Port())
	resp, err := fetchExpertFeed(context.Background(), port, url.Values{"since": {"4"}, "limit": {"2"}, "resident": {"0"}})
	if err != nil {
		t.Fatal(err)
	}
	if !resp.Available || resp.Forward != 9 || len(resp.Records) != 1 || got.Get("since") != "4" || got.Get("limit") != "2" || got.Get("resident") != "0" {
		t.Fatalf("resp %+v query %v", resp, got)
	}
	missing := httptest.NewServer(http.NotFoundHandler())
	defer missing.Close()
	u, _ = url.Parse(missing.URL)
	port, _ = strconv.Atoi(u.Port())
	if _, err := fetchExpertFeed(context.Background(), port, nil); err == nil {
		t.Fatal("404 runner: no error")
	}
}
