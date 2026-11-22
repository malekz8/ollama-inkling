// Package inklingweb is the fork's local web search and page fetch for
// Inkling's web_search and web_fetch tools. Search queries DuckDuckGo's HTML
// endpoint (no key, no account); fetch reads a public page and reduces it to
// text. Both run in the local server, so clients (ollama run, the studio
// shim, the sandboxed Pi agent) only ever talk to localhost.
package inklingweb

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	"golang.org/x/net/html"
)

const (
	userAgent = "Mozilla/5.0 (compatible; ollama-inkling web tool)"

	DefaultResults = 5
	MaxResults     = 10
	// DefaultFetchChars caps the page text a fetch returns; tool results are
	// prefilled, and on this setup prefill runs at ~90 tokens/s.
	DefaultFetchChars = 8000
	MaxFetchChars     = 20000

	maxBody      = 4 << 20
	maxRedirects = 5
	timeout      = 20 * time.Second
)

// Result is one search hit, shaped like Ollama's web_search results.
type Result struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Content string `json:"content"`
}

// Page is a fetched page as text, shaped like Ollama's web_fetch response.
type Page struct {
	Title     string   `json:"title"`
	URL       string   `json:"url"`
	Content   string   `json:"content"`
	Links     []string `json:"links,omitempty"`
	Truncated bool     `json:"truncated,omitempty"`
}

// ErrBlocked is returned for URLs that resolve to this machine or a private
// network: the tools are for the public web only.
var ErrBlocked = errors.New("only public web addresses can be fetched")

// Client runs searches and fetches. The zero value is ready to use.
type Client struct {
	// SearchURL overrides DuckDuckGo's HTML endpoint (tests).
	SearchURL string
	// AllowPrivate permits loopback and private addresses (tests only).
	AllowPrivate bool
	HTTP         *http.Client
}

func (c *Client) http() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	dialer := &net.Dialer{Timeout: 10 * time.Second}
	if !c.AllowPrivate {
		// Checked at connect time, after DNS, so a public name that resolves
		// to a private address (or rebinds to one) is refused too.
		dialer.Control = func(_, address string, _ syscall.RawConn) error {
			host, _, err := net.SplitHostPort(address)
			if err != nil {
				return err
			}
			if ip := net.ParseIP(host); ip == nil || !publicIP(ip) {
				return ErrBlocked
			}
			return nil
		}
	}
	transport := &http.Transport{DialContext: dialer.DialContext, Proxy: nil, TLSHandshakeTimeout: 10 * time.Second}
	return &http.Client{
		Timeout:   timeout,
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= maxRedirects {
				return errors.New("too many redirects")
			}
			return checkScheme(req.URL)
		},
	}
}

func publicIP(ip net.IP) bool {
	return !(ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() ||
		ip.IsInterfaceLocalMulticast() || ip.IsMulticast() || ip.IsUnspecified() ||
		ip.Equal(net.IPv4bcast) || isCGNAT(ip))
}

func isCGNAT(ip net.IP) bool {
	v4 := ip.To4()
	return v4 != nil && v4[0] == 100 && v4[1]&0xc0 == 64
}

func checkScheme(u *url.URL) error {
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("unsupported URL scheme %q", u.Scheme)
	}
	if u.User != nil {
		return errors.New("URLs with credentials are not fetched")
	}
	return nil
}

// Search returns up to max results (DefaultResults when max <= 0).
func (c *Client) Search(ctx context.Context, query string, max int) ([]Result, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, errors.New("empty search query")
	}
	if max <= 0 {
		max = DefaultResults
	}
	max = min(max, MaxResults)
	endpoint := c.SearchURL
	if endpoint == "" {
		endpoint = "https://html.duckduckgo.com/html/"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, strings.NewReader(url.Values{"q": {query}}.Encode()))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("User-Agent", userAgent)
	// Search reaches a fixed public endpoint; the private-address guard is
	// for fetches of model-chosen URLs.
	client := c.HTTP
	if client == nil {
		client = &http.Client{Timeout: timeout}
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("search: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("search: DuckDuckGo answered %s (it may be rate-limiting; try again later)", resp.Status)
	}
	doc, err := html.Parse(io.LimitReader(resp.Body, maxBody))
	if err != nil {
		return nil, fmt.Errorf("search: %w", err)
	}
	results := parseDuckDuckGo(doc, max)
	if len(results) == 0 && !hasNoResults(doc) {
		return nil, errors.New("search: DuckDuckGo returned no readable results (it may be rate-limiting; try again later)")
	}
	return results, nil
}

func parseDuckDuckGo(doc *html.Node, max int) []Result {
	var results []Result
	var walk func(*html.Node)
	walk = func(n *html.Node) {
		if len(results) >= max {
			return
		}
		if n.Type == html.ElementNode && n.Data == "div" && hasClass(n, "result") && !hasClass(n, "result--ad") {
			var r Result
			forEach(n, func(m *html.Node) {
				switch {
				case m.Data == "a" && hasClass(m, "result__a") && r.URL == "":
					r.Title, r.URL = textOf(m), resultURL(attr(m, "href"))
				case hasClass(m, "result__snippet") && r.Content == "":
					r.Content = textOf(m)
				}
			})
			if r.URL != "" && r.Title != "" {
				results = append(results, r)
			}
			return
		}
		for child := n.FirstChild; child != nil; child = child.NextSibling {
			walk(child)
		}
	}
	walk(doc)
	return results
}

func hasNoResults(doc *html.Node) bool {
	found := false
	forEach(doc, func(n *html.Node) {
		if hasClass(n, "no-results") {
			found = true
		}
	})
	return found
}

// resultURL undoes DuckDuckGo's redirect links (//duckduckgo.com/l/?uddg=...).
func resultURL(href string) string {
	u, err := url.Parse(href)
	if err != nil {
		return ""
	}
	if strings.HasSuffix(u.Host, "duckduckgo.com") && strings.HasPrefix(u.Path, "/l/") {
		if target := u.Query().Get("uddg"); target != "" {
			return target
		}
	}
	if u.Scheme == "" && u.Host != "" {
		u.Scheme = "https"
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return ""
	}
	return u.String()
}

// Fetch reads a public page and returns its text, at most maxChars runes
// (DefaultFetchChars when maxChars <= 0).
func (c *Client) Fetch(ctx context.Context, rawURL string, maxChars int) (Page, error) {
	if maxChars <= 0 {
		maxChars = DefaultFetchChars
	}
	maxChars = min(maxChars, MaxFetchChars)
	rawURL = strings.TrimSpace(rawURL)
	if !strings.Contains(rawURL, "://") {
		rawURL = "https://" + rawURL
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return Page{}, fmt.Errorf("fetch: %w", err)
	}
	if err := checkScheme(u); err != nil {
		return Page{}, fmt.Errorf("fetch: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return Page{}, err
	}
	req.Header.Set("User-Agent", userAgent)
	req.Header.Set("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5")
	resp, err := c.http().Do(req)
	if err != nil {
		if errors.Is(err, ErrBlocked) {
			return Page{}, ErrBlocked
		}
		return Page{}, fmt.Errorf("fetch: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return Page{}, fmt.Errorf("fetch: %s answered %s", u.Host, resp.Status)
	}
	body := io.LimitReader(resp.Body, maxBody)
	page := Page{URL: resp.Request.URL.String()}
	mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	switch {
	case mediaType == "" || mediaType == "text/html" || mediaType == "application/xhtml+xml":
		doc, err := html.Parse(body)
		if err != nil {
			return Page{}, fmt.Errorf("fetch: %w", err)
		}
		page.Title, page.Content, page.Links = pageText(doc, resp.Request.URL)
	case strings.HasPrefix(mediaType, "text/") || mediaType == "application/json" || strings.HasSuffix(mediaType, "+json") || strings.HasSuffix(mediaType, "+xml"):
		data, err := io.ReadAll(body)
		if err != nil {
			return Page{}, fmt.Errorf("fetch: %w", err)
		}
		page.Content = strings.ToValidUTF8(string(data), "")
	default:
		return Page{}, fmt.Errorf("fetch: %s is %s, not a text page", u.Host, mediaType)
	}
	if utf8.RuneCountInString(page.Content) > maxChars {
		page.Content, page.Truncated = string([]rune(page.Content)[:maxChars]), true
	}
	return page, nil
}

var skipped = map[string]bool{
	"script": true, "style": true, "noscript": true, "svg": true, "template": true, "iframe": true,
	"nav": true, "footer": true, "form": true, "button": true, "select": true,
}

var blocks = map[string]bool{
	"p": true, "div": true, "section": true, "article": true, "main": true, "aside": true, "header": true,
	"h1": true, "h2": true, "h3": true, "h4": true, "h5": true, "h6": true, "li": true, "ul": true, "ol": true,
	"table": true, "tr": true, "pre": true, "blockquote": true, "br": true, "hr": true, "dt": true, "dd": true,
	"figcaption": true,
}

// pageText reduces a document to its readable text: headings become "#"
// lines, list items "-" lines, table cells are separated by " | ".
func pageText(doc *html.Node, base *url.URL) (title, text string, links []string) {
	var b strings.Builder
	seen := map[string]bool{}
	newline := func() {
		s := b.String()
		if s != "" && !strings.HasSuffix(s, "\n\n") {
			if strings.HasSuffix(s, "\n") {
				b.WriteString("\n")
			} else {
				b.WriteString("\n\n")
			}
		}
	}
	var walk func(*html.Node, bool)
	walk = func(n *html.Node, pre bool) {
		switch n.Type {
		case html.TextNode:
			if pre {
				b.WriteString(n.Data)
				return
			}
			s := strings.Join(strings.Fields(n.Data), " ")
			lead := n.Data != "" && isSpace(rune(n.Data[0]))
			trail := n.Data != "" && isSpace(rune(n.Data[len(n.Data)-1]))
			if (lead || s == "") && needsSpace(&b) {
				b.WriteString(" ")
			}
			if s == "" {
				return
			}
			b.WriteString(s)
			if trail {
				b.WriteString(" ")
			}
			return
		case html.ElementNode:
			if n.Data == "title" && title == "" {
				title = textOf(n)
				return
			}
			if skipped[n.Data] {
				return
			}
			if n.Data == "a" {
				if u, err := base.Parse(attr(n, "href")); err == nil && (u.Scheme == "http" || u.Scheme == "https") {
					u.Fragment = ""
					if s := u.String(); !seen[s] && len(links) < 50 {
						seen[s] = true
						links = append(links, s)
					}
				}
			}
			block := blocks[n.Data]
			if block {
				newline()
				switch n.Data {
				case "h1", "h2", "h3", "h4", "h5", "h6":
					b.WriteString(strings.Repeat("#", int(n.Data[1]-'0')) + " ")
				case "li":
					b.WriteString("- ")
				}
			}
			if n.Data == "td" || n.Data == "th" {
				if s := b.String(); s != "" && !strings.HasSuffix(s, "\n") {
					b.WriteString(" | ")
				}
			}
			for child := n.FirstChild; child != nil; child = child.NextSibling {
				walk(child, pre || n.Data == "pre")
			}
			if block {
				newline()
			}
			return
		}
		for child := n.FirstChild; child != nil; child = child.NextSibling {
			walk(child, pre)
		}
	}
	walk(doc, false)
	lines := strings.Split(b.String(), "\n")
	for i, line := range lines {
		lines[i] = strings.TrimRight(strings.TrimLeft(line, " "), " ")
	}
	text = strings.TrimSpace(strings.Join(lines, "\n"))
	for strings.Contains(text, "\n\n\n") {
		text = strings.ReplaceAll(text, "\n\n\n", "\n\n")
	}
	return title, text, links
}

func needsSpace(b *strings.Builder) bool {
	s := b.String() // no copy
	return s != "" && !strings.HasSuffix(s, " ") && !strings.HasSuffix(s, "\n")
}

func isSpace(r rune) bool { return r == ' ' || r == '\n' || r == '\t' || r == '\r' || r == '\f' }

func attr(n *html.Node, key string) string {
	for _, a := range n.Attr {
		if a.Key == key {
			return a.Val
		}
	}
	return ""
}

func hasClass(n *html.Node, class string) bool {
	if n.Type != html.ElementNode {
		return false
	}
	for _, c := range strings.Fields(attr(n, "class")) {
		if c == class {
			return true
		}
	}
	return false
}

func forEach(n *html.Node, fn func(*html.Node)) {
	for child := n.FirstChild; child != nil; child = child.NextSibling {
		fn(child)
		forEach(child, fn)
	}
}

func textOf(n *html.Node) string {
	var b strings.Builder
	forEach(n, func(m *html.Node) {
		if m.Type == html.TextNode {
			b.WriteString(m.Data)
		}
	})
	return strings.Join(strings.Fields(b.String()), " ")
}
