package inkling2

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"
)

// TestExpertReadSpike measures reading single experts from a ~300 MB blob
// laid out like an oQ2.5e layer (expert axis first, six tensors), through the
// cache's F_NOCACHE file and its parallel readers. Set INKLING_SPIKE=1; the
// file goes to INKLING_SPIKE_DIR or the test's temp dir.
func TestExpertReadSpike(t *testing.T) {
	if os.Getenv("INKLING_SPIKE") == "" {
		t.Skip("set INKLING_SPIKE=1")
	}
	// w13 3-bit codes, scales, biases; w2 2-bit codes, scales, biases.
	strides := []int64{2304 * 216 * 4, 2304 * 36 * 2, 2304 * 36 * 2, 2304 * 36 * 4, 2304 * 18 * 2, 2304 * 18 * 2}
	const experts = 106
	var per int64
	for _, s := range strides {
		per += s
	}
	dir := os.Getenv("INKLING_SPIKE_DIR")
	if dir == "" {
		dir = t.TempDir()
	}
	path := filepath.Join(dir, "expert-read-spike.bin")
	defer os.Remove(path)
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	// Written through F_NOCACHE as well, so the reads below start cold.
	if err := disableFileCache(w); err != nil {
		t.Fatal(err)
	}
	chunk := make([]byte, 8<<20)
	for i := range chunk {
		chunk[i] = byte(i * 31)
	}
	for written := int64(0); written < per*experts; {
		n := min(int64(len(chunk)), per*experts-written)
		if _, err := w.Write(chunk[:n]); err != nil {
			t.Fatal(err)
		}
		written += n
	}
	if err := w.Sync(); err != nil {
		t.Fatal(err)
	}
	w.Close()

	f, err := openExpertFile(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.f.Close()
	var tensors [expertParts]expertTensor
	var offset int64
	for i, s := range strides {
		tensors[i] = expertTensor{file: f, offset: offset, stride: s}
		offset += s * experts
	}
	readOne := func(e int, dst [expertParts][]byte) error {
		for i, tensor := range tensors {
			if err := tensor.read(e, dst[i]); err != nil {
				return err
			}
		}
		return nil
	}
	newDst := func() [expertParts][]byte {
		var d [expertParts][]byte
		for i, s := range strides {
			d[i] = make([]byte, s)
		}
		return d
	}
	t.Logf("file %.0f MB, expert %.2f MB in %d ranges", float64(per*experts)/1e6, float64(per)/1e6, len(strides))

	r := rand.New(rand.NewPCG(1, 2))
	order := r.Perm(experts)
	// Single reader, random experts: latency per expert.
	dst := newDst()
	var lat []time.Duration
	start := time.Now()
	for _, e := range order[:48] {
		t0 := time.Now()
		if err := readOne(e, dst); err != nil {
			t.Fatal(err)
		}
		lat = append(lat, time.Since(t0))
	}
	elapsed := time.Since(start)
	slices.Sort(lat)
	t.Logf("1 reader: median %.3f ms, p90 %.3f ms per expert, %.0f MB/s", ms(lat[len(lat)/2]), ms(lat[len(lat)*9/10]), float64(per*48)/1e6/elapsed.Seconds())

	// Parallel readers, as the exact mode reads a layer's misses.
	for _, readers := range []int{4, 8} {
		var wg sync.WaitGroup
		next := make(chan int)
		start := time.Now()
		for range readers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				d := newDst()
				for e := range next {
					if err := readOne(e, d); err != nil {
						t.Error(err)
					}
				}
			}()
		}
		for _, e := range order[48:] {
			next <- e
		}
		close(next)
		wg.Wait()
		n := experts - 48
		elapsed := time.Since(start)
		t.Logf("%d readers: %d experts in %.1f ms, %.3f ms per expert, %.0f MB/s", readers, n, ms(elapsed), ms(elapsed)/float64(n), float64(per*int64(n))/1e6/elapsed.Seconds())
		r.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
	}
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
