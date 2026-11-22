package inklingweb

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const ddgPage = `<html><body><div id="links" class="results">
<div class="result results_links result--ad"><h2 class="result__title"><a class="result__a" href="https://ads.example/x">Ad</a></h2></div>
<div class="result results_links results_links_deep web-result">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://pkg.go.dev/context">context package - <b>Go</b> Packages</a></h2>
  <a class="result__snippet" href="https://pkg.go.dev/context">Package <b>context</b> defines the Context type.</a>
</div>
<div class="result results_links web-result">
  <h2 class="result__title"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgo.dev%2Fblog%2Fcontext&amp;rut=abc">Go Concurrency Patterns: Context</a></h2>
  <a class="result__snippet">How to use the context package.</a>
</div>
</div></body></html>`

func TestSearchParsesDuckDuckGo(t *testing.T) {
	var query string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.ParseForm()
		query = r.PostForm.Get("q")
		w.Write([]byte(ddgPage))
	}))
	defer srv.Close()
	c := &Client{SearchURL: srv.URL}
	results, err := c.Search(t.Context(), "  go context ", 5)
	if err != nil {
		t.Fatal(err)
	}
	if query != "go context" {
		t.Errorf("query sent = %q", query)
	}
	want := []Result{
		{"context package - Go Packages", "https://pkg.go.dev/context", "Package context defines the Context type."},
		{"Go Concurrency Patterns: Context", "https://go.dev/blog/context", "How to use the context package."},
	}
	if len(results) != len(want) {
		t.Fatalf("got %d results: %+v", len(results), results)
	}
	for i := range want {
		if results[i] != want[i] {
			t.Errorf("result %d = %+v, want %+v", i, results[i], want[i])
		}
	}
	if results, _ := c.Search(t.Context(), "go context", 1); len(results) != 1 {
		t.Errorf("max 1 returned %d results", len(results))
	}
	text := FormatResults("go context", want)
	if !strings.Contains(text, "2. Go Concurrency Patterns: Context\nhttps://go.dev/blog/context\n") {
		t.Errorf("formatted results:\n%s", text)
	}
}

func TestSearchReportsBlockedPage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`<html><body>please verify you are human</body></html>`))
	}))
	defer srv.Close()
	if _, err := (&Client{SearchURL: srv.URL}).Search(t.Context(), "x", 3); err == nil || !strings.Contains(err.Error(), "rate-limiting") {
		t.Fatalf("err = %v", err)
	}
}

func TestFetchReducesHTMLToText(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write([]byte(`<!doctype html><html><head><title> Release notes </title><style>p{}</style></head><body>
<nav><a href="/menu">Menu</a></nav>
<h1>Version 2.3</h1><p>Adds <b>web</b>   search.
It is <a href="/docs#x">documented</a>.</p>
<ul><li>fast</li><li>small</li></ul>
<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>
<pre>x  =  1
y = 2</pre><script>alert(1)</script>
</body></html>`))
	}))
	defer srv.Close()
	c := &Client{AllowPrivate: true}
	page, err := c.Fetch(t.Context(), srv.URL+"/notes", 0)
	if err != nil {
		t.Fatal(err)
	}
	want := "# Version 2.3\n\nAdds web search. It is documented.\n\n- fast\n\n- small\n\na | b\n\n1 | 2\n\nx  =  1\ny = 2"
	if page.Title != "Release notes" || page.Content != want {
		t.Errorf("title %q, content:\n%s\n--- want:\n%s", page.Title, page.Content, want)
	}
	if len(page.Links) != 1 || page.Links[0] != srv.URL+"/docs" {
		t.Errorf("links = %v (nav links and fragments should be dropped)", page.Links)
	}
	short, err := c.Fetch(t.Context(), srv.URL, 10)
	if err != nil || !short.Truncated || len([]rune(short.Content)) != 10 {
		t.Errorf("truncated fetch = %+v, %v", short, err)
	}
}

func TestFetchRefusesPrivateAddresses(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("secret"))
	}))
	defer srv.Close()
	c := &Client{}
	for _, u := range []string{srv.URL, "http://localhost:11435/api/tags", "http://10.0.0.1/", "http://169.254.169.254/latest/meta-data"} {
		if _, err := c.Fetch(t.Context(), u, 0); !errors.Is(err, ErrBlocked) {
			t.Errorf("Fetch(%s) error = %v, want ErrBlocked", u, err)
		}
	}
	for _, u := range []string{"file:///etc/passwd", "ftp://example.com/x", "https://user:pw@example.com/"} {
		if _, err := c.Fetch(t.Context(), u, 0); err == nil {
			t.Errorf("Fetch(%s) succeeded", u)
		}
	}
	// A redirect from a public page to a private address is refused at
	// connect time too.
	redirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, srv.URL, http.StatusFound)
	}))
	defer redirect.Close()
	if _, err := c.Fetch(t.Context(), redirect.URL, 0); !errors.Is(err, ErrBlocked) {
		t.Errorf("redirect error = %v, want ErrBlocked", err)
	}
}
