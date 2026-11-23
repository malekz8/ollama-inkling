package server

import (
	"context"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestChatHeartbeatSendsProgressWhileSilent(t *testing.T) {
	old := chatHeartbeatEvery
	chatHeartbeatEvery = 40 * time.Millisecond
	t.Cleanup(func() { chatHeartbeatEvery = old })

	ch := make(chan any, 16)
	h := newChatHeartbeat(true)
	go h.run(context.Background(), ch, "m")

	first := (<-ch).(api.ChatResponse)
	if first.Progress == nil || first.Progress.Phase != "prefill" {
		t.Fatalf("first heartbeat = %+v, want phase prefill", first.Progress)
	}
	h.observe("tool", "write", 1200)
	var got *api.GenerationProgress
	for got == nil || got.Phase != "tool" {
		got = (<-ch).(api.ChatResponse).Progress
	}
	if got.Tool != "write" || got.Chars != 1200 || got.Pieces != 1 {
		t.Fatalf("tool heartbeat = %+v", got)
	}

	// Regular output resets the timer: no heartbeat while it keeps flowing.
	for len(ch) > 0 {
		<-ch
	}
	deadline := time.Now().Add(150 * time.Millisecond)
	for time.Now().Before(deadline) {
		h.sent()
		time.Sleep(5 * time.Millisecond)
	}
	if n := len(ch); n != 0 {
		t.Fatalf("%d heartbeats while output was flowing", n)
	}

	h.stop()
	time.Sleep(3 * chatHeartbeatEvery)
	if n := len(ch); n != 0 {
		t.Fatalf("%d heartbeats after stop", n)
	}
}

func TestChatHeartbeatDisabledAndCancelled(t *testing.T) {
	old := chatHeartbeatEvery
	chatHeartbeatEvery = 10 * time.Millisecond
	t.Cleanup(func() { chatHeartbeatEvery = old })

	ch := make(chan any) // unbuffered and never read: a send would block
	off := newChatHeartbeat(false)
	go off.run(context.Background(), ch, "m")
	time.Sleep(50 * time.Millisecond)
	off.stop()

	ctx, cancel := context.WithCancel(context.Background())
	on := newChatHeartbeat(true)
	go on.run(ctx, ch, "m")
	time.Sleep(50 * time.Millisecond) // blocked in a send nobody reads
	cancel()
	on.stop() // must return: the cancelled context unblocks the send
}
