package inkling2

import (
	"container/list"
	"fmt"
	"os"
	"strings"
	"sync"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The token embedding of an oQ checkpoint is an affine-quantized table of
// vocab rows (~460 MB at 8 bits for Inkling 2 Mini), and a forward reads one
// row per token. OLLAMA_INKLING_EMBED=ssd (the default with the SSD expert
// cache) leaves the table in its blob and reads the rows a forward needs,
// keeping recently used rows in a small host LRU, so the table's RAM goes to
// expert slots instead. The rows are dequantized by the same MLX call as the
// resident table, so embeddings are bit-identical. ram loads the table.
const envEmbed = "OLLAMA_INKLING_EMBED"

// embedRowCache is the number of rows kept on the host (~2.4 KB each).
const embedRowCache = 8192

func embedFromSSD() (bool, error) {
	switch v := strings.ToLower(os.Getenv(envEmbed)); v {
	case "", "ssd":
		return true, nil
	case "ram":
		return false, nil
	default:
		return false, fmt.Errorf("%s=%q: want ssd or ram", envEmbed, v)
	}
}

// embedTensorNames are the blob names of the oQ embedding and its affine
// companions, as the manifest loader sees them.
func embedTensorNames() []string {
	base := oqPrefix + "embed.weight"
	return []string{base, base + ".scale", base + ".bias"}
}

type embedPart struct {
	file   *os.File
	offset int64
	stride int64 // bytes per row
	dtype  mlx.DType
	cols   int // elements per row
}

// ssdEmbedding implements nn.EmbeddingLayer over rows read from the blob.
type ssdEmbedding struct {
	parts     [3]embedPart // codes (U32), scales, biases
	vocab     int
	groupSize int
	bits      int
	files     []*os.File

	mu   sync.Mutex
	rows map[int32]*list.Element // row id -> LRU entry
	lru  list.List               // front: most recent; values *embedRow
	// reads counts rows read from the blob (tests).
	reads int
}

type embedRow struct {
	id    int32
	bytes [3][]byte
}

// openSSDEmbedding opens the embedding rows named by embedTensorNames in
// blobs (tensor name to safetensors file).
func openSSDEmbedding(c textConfig, blobs map[string]string) (*ssdEmbedding, error) {
	names := embedTensorNames()
	path, ok := blobs[names[0]]
	if !ok {
		return nil, fmt.Errorf("Inkling2 embedding %q has no blob", names[0])
	}
	h, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer h.Close()
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	e := &ssdEmbedding{vocab: c.VocabSize, files: []*os.File{f}, rows: map[int32]*list.Element{}}
	for i, name := range names {
		td, err := h.GetTensor(name)
		if err != nil {
			e.Close()
			return nil, fmt.Errorf("Inkling2 embedding tensor %q: %w", name, err)
		}
		var dtype mlx.DType
		if err := dtype.UnmarshalJSON([]byte(`"` + td.Dtype + `"`)); err != nil {
			e.Close()
			return nil, fmt.Errorf("Inkling2 embedding tensor %q dtype %s: %w", name, td.Dtype, err)
		}
		if len(td.Shape) != 2 || int(td.Shape[0]) != c.VocabSize {
			e.Close()
			return nil, fmt.Errorf("Inkling2 embedding tensor %q has shape %v, want [%d, columns]", name, td.Shape, c.VocabSize)
		}
		e.parts[i] = embedPart{file: f, offset: td.Offset(), stride: td.Size / int64(c.VocabSize), dtype: dtype, cols: int(td.Shape[1])}
	}
	codes, scales := e.parts[0], e.parts[1]
	switch {
	case codes.dtype != mlx.DTypeUint32 || codes.cols*32%c.HiddenSize != 0:
		e.Close()
		return nil, fmt.Errorf("Inkling2 embedding codes %v [%d, %d] do not pack %d columns", codes.dtype, c.VocabSize, codes.cols, c.HiddenSize)
	case scales.cols <= 0 || c.HiddenSize%scales.cols != 0 || e.parts[2].cols != scales.cols || e.parts[2].dtype != scales.dtype:
		e.Close()
		return nil, fmt.Errorf("Inkling2 embedding scales [%d] and biases [%d] do not match %d columns", scales.cols, e.parts[2].cols, c.HiddenSize)
	}
	e.bits, e.groupSize = codes.cols*32/c.HiddenSize, c.HiddenSize/scales.cols
	return e, nil
}

// row returns one token's three row slices, from the LRU or the blob.
func (e *ssdEmbedding) row(id int32) ([3][]byte, error) {
	if id < 0 || int(id) >= e.vocab {
		return [3][]byte{}, fmt.Errorf("Inkling2 embedding: token %d outside the vocabulary of %d", id, e.vocab)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if el, ok := e.rows[id]; ok {
		e.lru.MoveToFront(el)
		return el.Value.(*embedRow).bytes, nil
	}
	r := &embedRow{id: id}
	for i, p := range e.parts {
		buf := make([]byte, p.stride)
		if _, err := p.file.ReadAt(buf, p.offset+int64(id)*p.stride); err != nil {
			return [3][]byte{}, fmt.Errorf("Inkling2 embedding row %d: %w", id, err)
		}
		r.bytes[i] = buf
	}
	e.reads++
	e.rows[id] = e.lru.PushFront(r)
	if e.lru.Len() > embedRowCache {
		old := e.lru.Remove(e.lru.Back()).(*embedRow)
		delete(e.rows, old.id)
	}
	return r.bytes, nil
}

// Forward gathers the rows of indices, then dequantizes them exactly as
// nn.QuantizedEmbedding does for the resident table.
func (e *ssdEmbedding) Forward(indices *mlx.Array) *mlx.Array {
	shape := indices.Dims()
	ids := indices.AsType(mlx.DTypeInt32).Ints()
	local := make([]int32, len(ids))
	slot := map[int32]int32{}
	var unique []int32
	for i, id := range ids {
		s, ok := slot[int32(id)]
		if !ok {
			s = int32(len(unique))
			slot[int32(id)] = s
			unique = append(unique, int32(id))
		}
		local[i] = s
	}
	var bufs [3][]byte
	for i, p := range e.parts {
		bufs[i] = make([]byte, 0, int64(len(unique))*p.stride)
	}
	for _, id := range unique {
		r, err := e.row(id)
		if err != nil {
			panic(err)
		}
		for i := range bufs {
			bufs[i] = append(bufs[i], r[i]...)
		}
	}
	var tables [3]*mlx.Array
	for i, p := range e.parts {
		tables[i] = mlx.FromBytes(bufs[i], p.dtype, len(unique), p.cols)
	}
	at := mlx.FromValues(local, shape...)
	weight := tables[0].TakeAxis(at, 0)
	scales := tables[1].TakeAxis(at, 0)
	biases := tables[2].TakeAxis(at, 0)
	return mlx.Dequantize(weight, scales, biases, e.groupSize, e.bits, "affine", nil)
}

// AsLinear is not supported: Inkling 2 has its own output head.
func (e *ssdEmbedding) AsLinear() nn.LinearLayer {
	panic("Inkling2 SSD embedding cannot serve as a tied output head")
}

func (e *ssdEmbedding) Close() {
	for _, f := range e.files {
		f.Close()
	}
	e.files = nil
}
