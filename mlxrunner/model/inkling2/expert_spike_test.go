package inkling2

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestExpertSlotWriteSpike measures placing one expert (host bytes -> one
// slot of a GPU bank) with SliceUpdate. By default the bank is 64 MB; set
// INKLING_SPIKE=1 for a 360 MB bank (one real oQ2.5e w13+w2 layer).
//
// It checks that a bank held only by its Go handle is updated in place: the
// peak memory during the write must stay far below a second copy of the bank.
func TestExpertSlotWriteSpike(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal")
		}
		slots, rows, cols := 128, 2304, 54 // 2304*54*4 B = 0.5 MB per slot, 64 MB bank
		if os.Getenv("INKLING_SPIKE") != "" {
			cols = 305 // 2.81 MB per slot, 360 MB bank
		}
		slotBytes := rows * cols * 4
		bankBytes := slots * slotBytes
		host := make([]byte, slotBytes)
		for i := range host {
			host[i] = byte(i * 7)
		}
		write := func(bank *mlx.Array, slot int) {
			mlx.Scoped(func() {
				update := mlx.FromBytes(host, mlx.DTypeUint32, 1, rows, cols)
				bank.Set(bank.SliceUpdate(update, mlx.Slice(slot, slot+1), mlx.Slice(), mlx.Slice()))
			})
			mlx.Eval(bank)
		}
		measure := func(name string, bank *mlx.Array, before func(), after func()) (time.Duration, int) {
			const n = 64
			var total time.Duration
			worst, copies := 0, 0
			for i := range n {
				if before != nil {
					before()
				}
				mlx.ResetPeakMemory()
				base := mlx.ActiveMemory()
				ptr := bank.DataPointer()
				start := time.Now()
				write(bank, (i*37)%slots)
				elapsed := time.Since(start)
				extra := mlx.PeakMemory() - base
				moved := bank.DataPointer() != ptr
				if i == 0 {
					t.Logf("%s: first write %.3f ms, peak extra %.1f MB", name, float64(elapsed.Microseconds())/1000, float64(extra)/1e6)
				}
				total += elapsed
				worst = max(worst, extra)
				if moved {
					copies++
				}
				if after != nil {
					after()
				}
			}
			t.Logf("%s: %.3f ms per %.2f MB slot, peak extra %.1f MB (bank %.0f MB), %d of %d writes copied the bank",
				name, float64(total.Microseconds())/1000/n, float64(slotBytes)/1e6, float64(worst)/1e6, float64(bankBytes)/1e6, copies, n)
			return total / n, copies
		}

		mlx.Scoped(func() {
			bank := mlx.Zeros(mlx.DTypeUint32, slots, rows, cols)
			mlx.Eval(bank)

			measure("sole owner, write right after the last eval", bank, nil, nil)
			// The cache writes a slot only once the bank's last reader reports
			// its data available, and after a stream synchronize.
			_, copies := measure("sole owner, stream synchronized", bank, func() { mlx.DefaultStream().Synchronize() }, nil)
			if copies != 0 {
				t.Fatalf("%d synchronized slot writes copied the bank", copies)
			}
			// The written bytes land in the slot.
			got := bank.Slice(mlx.Slice(37, 38), mlx.Slice(0, 1), mlx.Slice(0, 4)).View(mlx.DTypeUint8).Bytes()
			for i, b := range got {
				if b != host[i] {
					t.Fatalf("slot byte %d = %d, want %d", i, b, host[i])
				}
			}

			// A second live handle on the bank (an unevaluated graph would do the
			// same) prevents donation: each write copies the whole bank.
			var alias *mlx.Array
			measure("second handle alive (copy)", bank, func() { alias = bank.Clone() }, func() { alias.Set(mlx.FromValue(0)) })

			// A queued GPU read of the bank (the previous token's forward in
			// flight) while the write is issued.
			var pending *mlx.Array
			measure("async read in flight", bank, func() {
				pending = mlx.ScopedArrays(func() []*mlx.Array {
					x := bank.Slice(mlx.Slice(0, slots/2), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32)
					return []*mlx.Array{mlx.Sum(x, 0, false)}
				})[0]
				mlx.AsyncEval(pending)
			}, func() { mlx.Eval(pending); pending.Set(mlx.FromValue(0)) })

			// The same read, but the write waits until the read reports its data
			// available (polled, as the fast mode does between tokens).
			polls := 0
			measure("async read completed (polled)", bank, func() {
				pending = mlx.ScopedArrays(func() []*mlx.Array {
					x := bank.Slice(mlx.Slice(0, slots/2), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32)
					return []*mlx.Array{mlx.Sum(x, 0, false)}
				})[0]
				mlx.AsyncEval(pending)
				for !pending.Available() {
					polls++
					time.Sleep(50 * time.Microsecond)
				}
			}, func() { pending.Set(mlx.FromValue(0)) })
			t.Logf("polls %d", polls)

			// Chunked banks of 16 slots: a forced copy costs 1/8 of the bank.
			chunk := mlx.Zeros(mlx.DTypeUint32, 16, rows, cols)
			mlx.Eval(chunk)
			var calias *mlx.Array
			slotsSaved := slots
			slots = 16
			measure("16-slot chunk, second handle alive", chunk, func() { calias = chunk.Clone() }, func() { calias.Set(mlx.FromValue(0)) })
			slots = slotsSaved
		})
	})
}
