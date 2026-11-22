package inkling2

import (
	"fmt"
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// oQ checkpoints that keep the publisher's NVFP4 experts (oQ4e) store each
// bank as MLX nvfp4 codes, E4M3 block scales and one FP32 global scale per
// expert in MLX's convention: amax * (448 * 6) / outer_scale_denominator
// (omlx/patches/inkling2/oq_virtual.py). With Maxima = global scale and a
// denominator of 448 * 6, the publisher's outer scale
// activation_max * amax / (denominator * 1536) is unchanged.
const oqNVFP4Denominator = mlx.Nvfp4MaxProduct

const (
	envNVFP4      = "OLLAMA_INKLING_NVFP4" // act (default) or weight
	nvfp4Act      = "act"
	nvfp4Weight   = "weight"
	nvfp4ModeHelp = "oQ NVFP4 experts: act quantizes activations like the publisher's reference, weight runs MLX weight-only nvfp4 (oMLX)"
)

// nvfp4WeightOnly reads how oQ NVFP4 banks run.
func nvfp4WeightOnly() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envNVFP4))); v {
	case "", nvfp4Act:
		return false, nil
	case nvfp4Weight:
		return true, nil
	default:
		return false, fmt.Errorf("%s=%q: want %s or %s", envNVFP4, v, nvfp4Act, nvfp4Weight)
	}
}

func oqNVFP4DenominatorArray() *mlx.Array {
	return mlx.FromValues([]float32{oqNVFP4Denominator}, 1)
}

func oqGlobalScaleName(bank string) string {
	return strings.TrimSuffix(bank, ".weight") + ".global_scale"
}
