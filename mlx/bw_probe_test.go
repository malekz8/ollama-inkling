package mlx

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// TestBandwidthProbe (MLX_BW_PROBE=1) times batch-1 quantized projections at
// Inkling's widths in a dependent chain, as a decode visit runs them, and
// reports the achieved weight bandwidth: the ceiling for GPU-side work.
func TestBandwidthProbe(t *testing.T) {
	if os.Getenv("MLX_BW_PROBE") == "" {
		t.Skip("set MLX_BW_PROBE=1")
	}
	withMLXThread(t, func(t *mlxthreadtest.T) {
		const width, out, n = 2304, 3072, 48
		vals := make([]float32, out*width)
		for i := range vals {
			vals[i] = float32(math.Sin(float64(i)*0.0137)) * 0.02
		}
		base := FromValues(vals, out, width).AsType(DTypeBFloat16)
		for _, bits := range []int{8, 4} {
			ws := make([][3]*Array, n)
			for i := range ws {
				w := base.Add(FromValue(float32(i) * 1e-3).AsType(DTypeBFloat16))
				q, s, b := Quantize(w, 64, bits, "affine")
				Eval(q, s, b)
				ws[i] = [3]*Array{q, s, b}
			}
			x0 := FromValues(vals[:width], 1, width).AsType(DTypeBFloat16)
			run := func() time.Duration {
				x := x0
				start := time.Now()
				for i := range ws {
					y := QuantizedMatmul(x, ws[i][0], ws[i][1], ws[i][2], true, 64, bits, "affine", nil)
					x = y.Slice(Slice(), Slice(0, width))
				}
				Eval(x)
				return time.Since(start)
			}
			run()
			best := time.Hour
			for range 10 {
				best = min(best, run())
			}
			bytes := float64(n) * float64(out*width) * (float64(bits)/8 + 4.0/64)
			t.Logf("%d-bit affine g64 [%d x %d], %d dependent: %.3f ms each, %.0f GB/s", bits, out, width, n,
				float64(best.Microseconds())/1e3/n, bytes/best.Seconds()/1e9)
		}
	})
}
