package inkling2

import (
	"fmt"
	"os"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_INKLING_FUSE=off restores the unfused decode graph. On (the default)
// runs the same operations, dtypes and rounding points in fewer kernels:
//
//   - the elementwise chains after the expert gathers (NVFP4 outer scale,
//     BF16 rounding, softcapped SwiGLU, routing weight) and the router's
//     selection score are compiled into one kernel each;
//   - the residual adds after attention and after the experts are compiled
//     into the short convolutions that produce them;
//   - the vocabulary softcap is one kernel;
//   - per-visit constant work is done once: FP32 copies of the norm weights
//     at load, one input norm when the three attention inputs are the same
//     array, and one padded row tile per projection input.
//
// Every change is bit-identical (fuse_test.go and real-weight KLD runs). The
// router's log-sigmoid weights are left unfused: compiled into one kernel,
// -logaddexp(-x, 0) rounds differently from the separate kernels.
const envFuse = "OLLAMA_INKLING_FUSE"

// fuseKernels is read once per process; tests switch it to compare graphs.
var fuseKernels = func() bool {
	on, err := fuseFromEnv()
	return on || err != nil
}()

// envAttnShort runs the fused relative-attention kernel for histories below
// the device's native split threshold too (local windows and short global
// histories), instead of the FP32-history fallback. Inkling's query is FP32,
// and there the kernel matches MLX's SDPA bit for bit (mlx
// TestRelativeAttentionShortWindow; real weights: same KLD to the last
// digit, 113.8 -> 110.8 ms/token). On by default.
const envAttnShort = "OLLAMA_INKLING_ATTN_SHORT"

var attnShort = func() bool {
	on, _ := attnShortFromEnv()
	mlx.RelativeAttentionShort = on
	return on
}()

func attnShortFromEnv() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envAttnShort))); v {
	case "", "on", "1", "true":
		return true, nil
	case "off", "0", "false":
		return false, nil
	default:
		return true, fmt.Errorf("%s=%q: want on or off", envAttnShort, v)
	}
}

// envNVFP4QMV runs every small decode gather (at most 32 routes) of the NVFP4
// experts through the custom gather QMV kernel, not only 4-row verifies.
const envNVFP4QMV = "OLLAMA_INKLING_NVFP4_QMV"

var nvfp4SmallQMV = func() bool {
	on, _ := nvfp4QMVFromEnv()
	return on
}()

func nvfp4QMVFromEnv() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envNVFP4QMV))); v {
	case "", "off", "0", "false":
		return false, nil
	case "on", "1", "true":
		return true, nil
	default:
		return false, fmt.Errorf("%s=%q: want on or off", envNVFP4QMV, v)
	}
}

// envRowTile1 (OLLAMA_INKLING_DECODE_TILE=1) runs a single-row decode's
// projections unpadded instead of on the 8-row tile that verify forwards use:
// MLX's one-row kernel streams the weights ~25% faster, but rounds BF16
// results differently from the tile (near-exact; plain and speculative steps
// then differ slightly more). Default 8.
const envDecodeTile = "OLLAMA_INKLING_DECODE_TILE"

var decodeRowTile1 = func() bool {
	one, _ := decodeTileFromEnv()
	return one
}()

func decodeTileFromEnv() (bool, error) {
	switch v := strings.TrimSpace(os.Getenv(envDecodeTile)); v {
	case "", "8":
		return false, nil
	case "1":
		return true, nil
	default:
		return false, fmt.Errorf("%s=%q: want 1 or 8", envDecodeTile, v)
	}
}

func fuseFromEnv() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envFuse))); v {
	case "", "on", "1", "true":
		return true, nil
	case "off", "0", "false":
		return false, nil
	default:
		return true, fmt.Errorf("%s=%q: want on or off", envFuse, v)
	}
}

// f32Weight is the FP32 copy made at load when fusion is on.
func f32Weight(weight, f32 *mlx.Array) *mlx.Array {
	if fuseKernels && f32 != nil {
		return f32
	}
	return weight
}

// hoistNormWeights makes the FP32 norm weights modelRMS would otherwise cast
// on every call. Layers that share one norm array share one copy.
func (m *targetModel) hoistNormWeights() {
	copies := map[*mlx.Array]*mlx.Array{}
	widen := func(w *mlx.Array) *mlx.Array {
		if w == nil {
			return nil
		}
		if c, ok := copies[w]; ok {
			return c
		}
		c := w.AsType(mlx.DTypeFloat32)
		copies[w] = c
		return c
	}
	m.EmbedNormF32, m.OutputNormF32 = widen(m.EmbedNorm), widen(m.OutputNorm)
	for i := range m.Layers {
		l := &m.Layers[i]
		l.AttentionNormF32 = make([]*mlx.Array, len(l.AttentionNorm))
		for j, w := range l.AttentionNorm {
			l.AttentionNormF32[j] = widen(w)
		}
		l.FeedForwardNormF32 = widen(l.FeedForwardNorm)
	}
}

func (l *decoderLayer) attentionNorm(i int) *mlx.Array {
	var f32 *mlx.Array
	if i < len(l.AttentionNormF32) {
		f32 = l.AttentionNormF32[i]
	}
	return f32Weight(l.AttentionNorm[i], f32)
}

func (l *decoderLayer) feedForwardNorm() *mlx.Array {
	return f32Weight(l.FeedForwardNorm, l.FeedForwardNormF32)
}

// --- residual adds ------------------------------------------------------------

// The short convolution's BF16 output added to the residual in FP32, as
// afterAttention (FP32 result) and the visit's final add (rounded to dtype)
// do. dtype is mlx.DTypeFloat32 for the first.
func convTapsAdd(dtype mlx.DType) mlx.CompileFunc {
	return func(inputs ...*mlx.Array) []*mlx.Array {
		residual := inputs[len(inputs)-1]
		conv := convTaps(inputs[:len(inputs)-1]...)[0]
		sum := mlx.Add(residual.AsType(mlx.DTypeFloat32), conv.AsType(mlx.DTypeFloat32))
		return []*mlx.Array{sum.AsType(dtype)}
	}
}

var (
	compiledConvAddF32  = mlx.Compile("InklingConvAddF32", convTapsAdd(mlx.DTypeFloat32))
	compiledConvAddBF16 = mlx.Compile("InklingConvAddBF16", convTapsAdd(mlx.DTypeBFloat16))
)

// fusedConvAdd returns the compiled convolution and residual add whose sum
// rounds to dtype, or nil when the unfused graph runs.
func fusedConvAdd(dtype mlx.DType) mlx.CompileFunc {
	if !fuseKernels || !mlx.MetalIsAvailable() {
		return nil
	}
	switch dtype {
	case mlx.DTypeFloat32:
		return compiledConvAddF32
	case mlx.DTypeBFloat16:
		return compiledConvAddBF16
	}
	return nil
}

// --- expert epilogues ---------------------------------------------------------

// The NVFP4 down projection's outer scale and BF16 rounding, widened to FP32
// for the sum over experts (expertBank.project, then combine's cast).
var compiledDownEpilogue = mlx.Compile("InklingDownEpilogue", func(inputs ...*mlx.Array) []*mlx.Array {
	result, xmax, wmax, denom, ids := inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]
	outer := nvfp4OuterScale(xmax, wmax, denom, ids)
	return []*mlx.Array{mlx.Mul(result, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32)}
}, mlx.Shapeless())

type swigluKey struct {
	gateCap, upCap float32
	dtype          mlx.DType
}

var swigluCompiled sync.Map // swigluKey -> mlx.CompileFunc

// compiledSwiGLU is weightedSwiGLU after the projection's cast to FP32, for
// banks without the NVFP4 epilogue (affine, weight-only NVFP4, float).
func compiledSwiGLU(gateCap, upCap float32, dtype mlx.DType) mlx.CompileFunc {
	key := swigluKey{gateCap, upCap, dtype}
	if f, ok := swigluCompiled.Load(key); ok {
		return f.(mlx.CompileFunc)
	}
	f := mlx.Compile(fmt.Sprintf("InklingSwiGLU_%g_%g_%d", gateCap, upCap, dtype), func(inputs ...*mlx.Array) []*mlx.Array {
		gate, up, scores := inputs[0].AsType(mlx.DTypeFloat32), inputs[1].AsType(mlx.DTypeFloat32), inputs[2]
		return []*mlx.Array{weightedSwiGLU(gate, up, scores, gateCap, upCap, dtype)}
	}, mlx.Shapeless())
	actual, _ := swigluCompiled.LoadOrStore(key, f)
	return actual.(mlx.CompileFunc)
}

// --- router -------------------------------------------------------------------

var compiledSelection = mlx.Compile("InklingRouterSelection", func(inputs ...*mlx.Array) []*mlx.Array {
	return []*mlx.Array{routerSelectionGraph(inputs[0], inputs[1])}
}, mlx.Shapeless())

// --- vocabulary softcap -------------------------------------------------------

var softcapCompiled sync.Map // float32 -> mlx.CompileFunc

func compiledSoftcap(cap float32) mlx.CompileFunc {
	if f, ok := softcapCompiled.Load(cap); ok {
		return f.(mlx.CompileFunc)
	}
	f := mlx.Compile(fmt.Sprintf("InklingSoftcap_%g", cap), func(inputs ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{softcap(inputs[0], cap)}
	}, mlx.Shapeless())
	actual, _ := softcapCompiled.LoadOrStore(cap, f)
	return actual.(mlx.CompileFunc)
}

// headSoftcap is softcap for the vocabulary logits.
func headSoftcap(x *mlx.Array, cap float32) *mlx.Array {
	if cap <= 0 || !fuseKernels || !mlx.MetalIsAvailable() {
		return softcap(x, cap)
	}
	return compiledSoftcap(cap)(x)[0]
}
