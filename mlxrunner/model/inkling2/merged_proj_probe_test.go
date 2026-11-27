package inkling2

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// TestMergedProjectionTiming (INKLING_PROBE=1): one quantized matmul over a
// local layer's row-concatenated in_proj vs its six slices, on the 8-row
// decode tile, in a dependent chain of 48 visits. Not bit-identical at 8
// rows (MLX tiles the wider matrix differently).
func TestMergedProjectionTiming(t *testing.T) {
	if os.Getenv("INKLING_PROBE") == "" {
		t.Skip("set INKLING_PROBE=1")
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const in, visits = 2304, 48
			widths := []int{3072, 1024, 1024, 768, 3072, 24}
			total := 0
			for _, w := range widths {
				total += w
			}
			vals := make([]float32, total*in)
			for i := range vals {
				vals[i] = float32(math.Sin(float64(i)*0.0131)) * 0.03
			}
			base := mlx.FromValues(vals, total, in).AsType(mlx.DTypeBFloat16)
			type layer struct {
				full  nn.LinearLayer
				parts []nn.LinearLayer
			}
			layers := make([]layer, visits)
			for v := range layers {
				q, s, b := mlx.Quantize(base.Add(mlx.FromValue(float32(v)*1e-3).AsType(mlx.DTypeBFloat16)), 64, 8, "affine")
				mlx.Eval(q, s, b)
				m := oqMatrix{weight: q, scales: s, biases: b, bits: 8, groupSize: 64}
				layers[v].full = m.linear()
				start := 0
				for _, w := range widths {
					layers[v].parts = append(layers[v].parts, m.rows(start, start+w).linear())
					start += w
				}
			}
			for _, tileRows := range []int{8, 1} {
				xv := make([]float32, tileRows*in)
				for i := range xv {
					xv[i] = float32(math.Cos(float64(i) * 0.071))
				}
				x0 := mlx.FromValues(xv, tileRows, in).AsType(mlx.DTypeBFloat16)
				run := func(merged bool) time.Duration {
					x := x0
					start := time.Now()
					for _, l := range layers {
						var y *mlx.Array
						if merged {
							y = l.full.Forward(x)
						} else {
							var outs []*mlx.Array
							for _, p := range l.parts {
								outs = append(outs, p.Forward(x))
							}
							y = mlx.Concatenate(outs, 1)
						}
						x = y.Slice(mlx.Slice(), mlx.Slice(0, in))
					}
					mlx.Eval(x)
					return time.Since(start)
				}
				for _, merged := range []bool{false, true, false, true} {
					run(merged)
					best := time.Hour
					for range 10 {
						best = min(best, run(merged))
					}
					t.Logf("tile %d rows, merged %v: %.3f ms per visit", tileRows, merged, float64(best.Microseconds())/1e3/visits)
				}
			}
		})
	})
}
