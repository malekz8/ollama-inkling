package inkling2

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Short target forwards cover the anchor and up to seven draft proposals.
const shortTargetRows = 8

// projectTarget keeps the same matrix shape for short prefill, ordinary
// decode, and draft verification. Different MLX kernels round BF16 results
// differently, and the routed experts can amplify that difference. Flatten
// requests before partitioning the rows so joining a batch cannot change the
// kernel either. Larger prefill forwards keep the usual projection path.
func projectTarget(projection nn.LinearLayer, x *mlx.Array) *mlx.Array {
	if x.NumDims() != 3 || x.Dim(1) > shortTargetRows {
		return projection.Forward(x)
	}
	rows, tokens, hidden := x.Dim(0), x.Dim(1), x.Dim(2)
	total := rows * tokens
	if total == 0 || (decodeRowTile1 && total == 1) {
		return projection.Forward(x)
	}
	x = x.Reshape(total, hidden)
	var results []*mlx.Array
	for begin := 0; begin < total; begin += shortTargetRows {
		end := min(total, begin+shortTargetRows)
		n := end - begin
		tile := x.Slice(mlx.Slice(begin, end), mlx.Slice())
		if n < shortTargetRows {
			tile = mlx.PadConstant(tile, []int{0}, []int{0}, []int{shortTargetRows - n})
		}
		result := projection.Forward(tile)
		if n < shortTargetRows {
			result = result.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		results = append(results, result)
	}
	out := results[0]
	if len(results) > 1 {
		out = mlx.Concatenate(results, 0)
	}
	return out.Reshape(rows, tokens, out.Dim(1))
}

// projectTargets is projectTarget for each projection of one input. With
// fusion on, the input's row tiles are reshaped and padded once for all of
// them; each projection sees the same tiles, so the results are unchanged.
func projectTargets(x *mlx.Array, projections ...nn.LinearLayer) []*mlx.Array {
	out := make([]*mlx.Array, len(projections))
	if !fuseKernels || len(projections) < 2 || x.NumDims() != 3 || x.Dim(1) > shortTargetRows || x.Dim(0)*x.Dim(1) == 0 ||
		(decodeRowTile1 && x.Dim(0)*x.Dim(1) == 1) {
		for i, p := range projections {
			out[i] = projectTarget(p, x)
		}
		return out
	}
	rows, tokens, hidden := x.Dim(0), x.Dim(1), x.Dim(2)
	total := rows * tokens
	flat := x.Reshape(total, hidden)
	results := make([][]*mlx.Array, len(projections))
	for begin := 0; begin < total; begin += shortTargetRows {
		end := min(total, begin+shortTargetRows)
		n := end - begin
		tile := flat.Slice(mlx.Slice(begin, end), mlx.Slice())
		if n < shortTargetRows {
			tile = mlx.PadConstant(tile, []int{0}, []int{0}, []int{shortTargetRows - n})
		}
		for i, p := range projections {
			result := p.Forward(tile)
			if n < shortTargetRows {
				result = result.Slice(mlx.Slice(0, n), mlx.Slice())
			}
			results[i] = append(results[i], result)
		}
	}
	for i, parts := range results {
		joined := parts[0]
		if len(parts) > 1 {
			joined = mlx.Concatenate(parts, 0)
		}
		out[i] = joined.Reshape(rows, tokens, joined.Dim(1))
	}
	return out
}
