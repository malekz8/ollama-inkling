package inkling2

import (
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/ollama/ollama/mlx"
)

// Loop decoding settings (Liu et al., "Decoding Looped Transformers Better
// for (Almost) Free", arXiv 2610.02185).
//
// OLLAMA_INKLING_PASSES runs the core loop fewer times than the checkpoint's
// num_passes (2 instead of 3 skips 12 of 48 visits). The visit plan, its
// caches and the expert cache follow the shorter plan; the drafter's target
// visits are remapped to the same layers of the last pass that runs.
//
// OLLAMA_INKLING_LOOPCD_OMEGA turns on LoopCD-Hidden: before the post-loop
// (coda) layers, the residual stream of the last pass is pushed away from the
// first pass's, s' = s_R + omega (s_R - s_1), over every core block and the
// partial sum. The coda runs once, so it adds no visits and no expert reads.
// 0 (the default) is today's decoding, bit for bit. The paper's generation
// window is 0.2-0.3 and generation collapses past ~0.6.
//
// Both are read at model load and stay fixed for the process, so the prefix
// cache never mixes caches built under different settings.
const (
	envLoopPasses = "OLLAMA_INKLING_PASSES"
	envLoopCD     = "OLLAMA_INKLING_LOOPCD_OMEGA"
)

type loopSettings struct {
	passes int     // passes that run; 0 keeps the checkpoint's
	omega  float32 // LoopCD-Hidden strength; 0 is off
}

func loopSettingsFromEnv() (loopSettings, error) {
	var s loopSettings
	if v := os.Getenv(envLoopPasses); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return s, fmt.Errorf("%s=%q: want a pass count >= 1", envLoopPasses, v)
		}
		s.passes = n
	}
	if v := os.Getenv(envLoopCD); v != "" {
		w, err := strconv.ParseFloat(v, 64)
		if err != nil || w < 0 || w > 4 || math.IsNaN(w) {
			return s, fmt.Errorf("%s=%q: want a strength in [0, 4]", envLoopCD, v)
		}
		s.omega = float32(w)
	}
	return s, nil
}

// withPasses returns the config with the loop shortened to passes. A count
// of 0 or the checkpoint's own count changes nothing.
func (c textConfig) withPasses(passes int) (textConfig, error) {
	if passes == 0 || c.Loop == nil || passes == c.Loop.Passes {
		return c, nil
	}
	if passes > c.Loop.Passes {
		return c, fmt.Errorf("%s=%d: the checkpoint loops %d times; more passes are untrained", envLoopPasses, passes, c.Loop.Passes)
	}
	if passes < 2 {
		// executionPlan requires a repeated core; one pass is the prelude,
		// core and coda in order without messages, which this model never saw.
		return c, fmt.Errorf("%s=%d: at least 2 passes are supported", envLoopPasses, passes)
	}
	loop := *c.Loop
	loop.Passes = passes
	c.Loop = &loop
	return c, nil
}

// remapTaps maps target visit indices of the trained plan onto plan. A visit
// keeps its layer; one in a pass that no longer runs moves to the same layer
// in the last pass that does. The final index (the output hidden state)
// becomes len(plan).
func remapTaps(taps []int, trained, plan []layerVisit) ([]int, error) {
	if len(trained) == len(plan) {
		return taps, nil
	}
	last := 0
	for _, v := range plan {
		last = max(last, v.pass)
	}
	index := map[[2]int]int{}
	for i, v := range plan {
		index[[2]int{v.layer, v.pass}] = i
	}
	out := make([]int, len(taps))
	for i, t := range taps {
		switch {
		case t == len(trained):
			out[i] = len(plan)
		case t >= 0 && t < len(trained):
			v := trained[t]
			j, ok := index[[2]int{v.layer, min(v.pass, last)}]
			if !ok {
				return nil, fmt.Errorf("Inkling2 MTP target visit %d (layer %d pass %d) has no visit in the %d-visit plan", t, v.layer, v.pass, len(plan))
			}
			out[i] = j
		default:
			return nil, fmt.Errorf("invalid Inkling2 MTP target visit %d", t)
		}
	}
	for i := 1; i < len(out); i++ {
		if out[i] <= out[i-1] {
			return nil, fmt.Errorf("Inkling2 MTP target visits %v collapse to %v in the %d-visit plan", taps, out, len(plan))
		}
	}
	return out, nil
}

// contrastPasses returns final + omega (final - first) over the arrays that
// differ between the passes: blocks from index from on and the partial sum.
// The prelude blocks before from are shared and kept as they are. The update
// runs in FP32 and each array keeps its dtype.
func contrastPasses(final, first residualStream, from int, omega float32) residualStream {
	push := func(a, b *mlx.Array) *mlx.Array {
		a32 := a.AsType(mlx.DTypeFloat32)
		d := mlx.Sub(a32, b.AsType(mlx.DTypeFloat32))
		return mlx.Add(a32, mlx.MulScalar(d, omega)).AsType(a.DType())
	}
	out := residualStream{blocks: make([]*mlx.Array, len(final.blocks))}
	copy(out.blocks, final.blocks)
	for i := from; i < len(final.blocks) && i < len(first.blocks); i++ {
		out.blocks[i] = push(final.blocks[i], first.blocks[i])
	}
	out.partial = push(final.partial, first.partial)
	return out
}
