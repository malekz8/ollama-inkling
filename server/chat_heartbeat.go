package server

import (
	"context"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
)

// chatHeartbeatEvery is how long a streaming chat may stay silent before a
// progress response is sent.
var chatHeartbeatEvery = 2 * time.Second

// chatHeartbeat sends progress responses on a streaming chat while nothing
// else is sent: during prefill, and while a parser holds output back (a tool
// call is sent only once its JSON is complete, which can take minutes for a
// large file). Clients can show what the model is doing, and a client that
// went away is noticed on the next write, which cancels the request.
type chatHeartbeat struct {
	enabled bool

	mu       sync.Mutex
	phase    string
	tool     string
	chars    int
	pieces   int
	lastSent time.Time

	stopOnce sync.Once
	stopCh   chan struct{}
	done     chan struct{}
}

func newChatHeartbeat(enabled bool) *chatHeartbeat {
	return &chatHeartbeat{enabled: enabled, phase: "prefill", lastSent: time.Now(),
		stopCh: make(chan struct{}), done: make(chan struct{})}
}

// observe records the parser state after one runner output.
func (h *chatHeartbeat) observe(phase, tool string, chars int) {
	h.mu.Lock()
	h.phase, h.tool, h.chars = phase, tool, chars
	h.pieces++
	h.mu.Unlock()
}

// sent records that a regular response went out.
func (h *chatHeartbeat) sent() {
	h.mu.Lock()
	h.lastSent = time.Now()
	h.mu.Unlock()
}

// due returns the progress to send now, if the stream has been silent long enough.
func (h *chatHeartbeat) due(now time.Time) *api.GenerationProgress {
	h.mu.Lock()
	defer h.mu.Unlock()
	if now.Sub(h.lastSent) < chatHeartbeatEvery {
		return nil
	}
	h.lastSent = now
	return &api.GenerationProgress{Phase: h.phase, Tool: h.tool, Chars: h.chars, Pieces: h.pieces}
}

// run sends heartbeats to ch until stop or ctx ends. Call stop before ch is closed.
func (h *chatHeartbeat) run(ctx context.Context, ch chan any, model string) {
	defer close(h.done)
	if !h.enabled {
		<-h.stopCh
		return
	}
	tick := time.NewTicker(chatHeartbeatEvery / 4)
	defer tick.Stop()
	for {
		select {
		case <-h.stopCh:
			return
		case <-ctx.Done():
			return
		case now := <-tick.C:
			p := h.due(now)
			if p == nil {
				continue
			}
			res := api.ChatResponse{Model: model, CreatedAt: now.UTC(),
				Message: api.Message{Role: "assistant"}, Progress: p}
			select {
			case ch <- res:
			case <-h.stopCh:
				return
			case <-ctx.Done():
				return
			}
		}
	}
}

// stop ends run and waits for it, so no heartbeat follows the final response.
func (h *chatHeartbeat) stop() {
	h.stopOnce.Do(func() { close(h.stopCh) })
	<-h.done
}
