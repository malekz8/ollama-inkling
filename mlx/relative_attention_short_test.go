package mlx

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// With RelativeAttentionShort, Inkling's local-window decode shape (24/8
// heads, window 1024, FP32 query) runs the split kernel below the native
// split threshold; report how far it is from MLX's one-pass SDPA.
func TestRelativeAttentionShortWindow(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires a qualified relative-attention device")
		}
		RelativeAttentionShort = true
		defer func() { RelativeAttentionShort = false }()
		scale := float32(1 / math.Sqrt(128))
		for _, tc := range []struct{ queries, keys, window int }{{1, 1024, 1024}, {4, 1027, 1024}, {1, 600, 1024}, {1, 2500, 0}} {
			Scoped(func() {
				q, k, v, table, sink := relativeAttentionInputs(tc.queries, tc.keys, 24, 8, 128, 1024)
				query := q.AsType(DTypeFloat32)
				got := RelativePositionAttention(query, k, v, table, sink, tc.window, scale)
				if got == nil {
					t.Fatalf("%+v: declined", tc)
				}
				want := stockRelativeAttention(query, k.AsType(DTypeFloat32), v.AsType(DTypeFloat32), table, sink, tc.window, scale)
				diff := got.Subtract(want).Abs().Reshape(-1)
				maxDiff := diff.MaxAxis(0, false).Float()
				same := got.View(DTypeUint32).Equal(want.View(DTypeUint32)).AsType(DTypeInt32).Reshape(-1).SumAxis(0, false).Int()
				t.Logf("%s: max |diff| %.3g, %d of %d FP32 values identical", fmt.Sprintf("%+v", tc), maxDiff, same, got.Size())
			})
		}
	})
}
