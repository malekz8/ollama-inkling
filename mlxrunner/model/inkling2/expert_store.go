package inkling2

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlx"
)

// expertParts is the number of byte ranges of one expert: codes, scales and
// biases of the gate/up bank, then of the down bank.
const expertParts = 6

// expertFile is a blob opened once for positional reads. On macOS the file
// is opened with F_NOCACHE so expert reads leave no second copy in the file
// cache.
type expertFile struct {
	path string
	f    *os.File
}

func openExpertFile(path string) (*expertFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if err := disableFileCache(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("disable file cache for %s: %w", path, err)
	}
	return &expertFile{path: path, f: f}, nil
}

// expertTensor is one stored bank tensor, expert axis first, so one expert is
// one contiguous range of stride bytes.
type expertTensor struct {
	file   *expertFile
	offset int64
	stride int64
	dtype  mlx.DType
	dims   []int // per-expert shape
}

func (t expertTensor) read(expert int, dst []byte) error {
	if int64(len(dst)) != t.stride {
		return fmt.Errorf("expert read buffer has %d bytes, want %d", len(dst), t.stride)
	}
	_, err := t.file.f.ReadAt(dst, t.offset+int64(expert)*t.stride)
	return err
}

type expertBankSource struct {
	codes, scales, biases expertTensor
	bits, groupSize       int
}

func (b expertBankSource) tensors() [3]expertTensor {
	return [3]expertTensor{b.codes, b.scales, b.biases}
}

type expertLayerSource struct {
	gateUp, down expertBankSource
}

func (l expertLayerSource) tensors() [expertParts]expertTensor {
	g, d := l.gateUp.tensors(), l.down.tensors()
	return [expertParts]expertTensor{g[0], g[1], g[2], d[0], d[1], d[2]}
}

// bytes is one expert's size in both banks.
func (l expertLayerSource) bytes() int64 {
	var n int64
	for _, t := range l.tensors() {
		n += t.stride
	}
	return n
}

// expertStore reads single experts of every MoE layer from the blob files.
type expertStore struct {
	experts int
	layers  []expertLayerSource
	files   []*expertFile
	names   []string

	jobs      chan expertReadJob
	workers   sync.WaitGroup
	closeOnce sync.Once

	bytesRead atomic.Int64
	reads     atomic.Int64
}

type expertReadJob struct {
	layer, expert int
	dst           [expertParts][]byte
	done          func(error)
}

func expertBankName(layer int, bank string) string {
	return fmt.Sprintf("%slayers.%d.mlp.experts.%s.weight", oqPrefix, layer, bank)
}

// openExpertStore opens the expert banks of every layer. blobs maps tensor
// names (as stored in the blobs: "X.weight", "X.weight.scale",
// "X.weight.bias") to the file that holds them; companions may live in the
// weight's blob.
func openExpertStore(c textConfig, blobs map[string]string, readers int) (*expertStore, error) {
	s := &expertStore{experts: c.Experts, layers: make([]expertLayerSource, c.NumLayers)}
	opened := map[string]*expertFile{}
	headers := map[string]*safetensors.TensorExtractor{}
	defer func() {
		for _, h := range headers {
			h.Close()
		}
	}()
	tensor := func(name string, fallback string) (expertTensor, error) {
		path, ok := blobs[name]
		if !ok {
			path, ok = blobs[fallback]
		}
		if !ok {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q has no blob", name)
		}
		h, ok := headers[path]
		if !ok {
			var err error
			if h, err = safetensors.OpenForExtraction(path); err != nil {
				return expertTensor{}, fmt.Errorf("open %s: %w", path, err)
			}
			headers[path] = h
		}
		td, err := h.GetTensor(name)
		if err != nil {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q: %w", name, err)
		}
		var dtype mlx.DType
		if err := dtype.UnmarshalJSON([]byte(`"` + td.Dtype + `"`)); err != nil {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q dtype %s: %w", name, td.Dtype, err)
		}
		if len(td.Shape) != 3 || int(td.Shape[0]) != c.Experts {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q has shape %v, want %d experts first", name, td.Shape, c.Experts)
		}
		f, ok := opened[path]
		if !ok {
			if f, err = openExpertFile(path); err != nil {
				return expertTensor{}, err
			}
			opened[path] = f
			s.files = append(s.files, f)
		}
		return expertTensor{
			file: f, offset: td.Offset(), stride: td.Size / int64(c.Experts), dtype: dtype,
			dims: []int{int(td.Shape[1]), int(td.Shape[2])},
		}, nil
	}
	bank := func(layer int, name string, rows, in int) (expertBankSource, error) {
		base := expertBankName(layer, name)
		codes, err := tensor(base, base)
		if err != nil {
			return expertBankSource{}, err
		}
		scales, err := tensor(base+".scale", base)
		if err != nil {
			return expertBankSource{}, err
		}
		biases, err := tensor(base+".bias", base)
		if err != nil {
			return expertBankSource{}, err
		}
		s.names = append(s.names, base, base+".scale", base+".bias")
		groups := scales.dims[1]
		switch {
		case codes.dtype != mlx.DTypeUint32 || codes.dims[0] != rows || codes.dims[1]*32%in != 0:
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q: %v %v, want U32 [%d, packed %d columns]", base, codes.dtype, codes.dims, rows, in)
		case !slices.Equal(scales.dims, biases.dims) || scales.dims[0] != rows || groups <= 0 || in%groups != 0 || scales.dtype != biases.dtype:
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q scales %v %v and biases %v %v do not match", base, scales.dtype, scales.dims, biases.dtype, biases.dims)
		}
		src := expertBankSource{codes: codes, scales: scales, biases: biases, bits: codes.dims[1] * 32 / in, groupSize: in / groups}
		if !slices.Contains(oqAffineBits, src.bits) || !slices.Contains([]int{32, 64, 128}, src.groupSize) {
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q has unsupported affine %d-bit group size %d", base, src.bits, src.groupSize)
		}
		return src, nil
	}
	for i := range c.NumLayers {
		gateUp, err := bank(i, "w13", 2*c.ExpertWidth, c.HiddenSize)
		if err != nil {
			s.Close()
			return nil, err
		}
		down, err := bank(i, "w2", c.HiddenSize, c.ExpertWidth)
		if err != nil {
			s.Close()
			return nil, err
		}
		s.layers[i] = expertLayerSource{gateUp: gateUp, down: down}
	}
	s.jobs = make(chan expertReadJob, 1024)
	for range max(1, readers) {
		s.workers.Add(1)
		go s.worker()
	}
	return s, nil
}

func (s *expertStore) worker() {
	defer s.workers.Done()
	for job := range s.jobs {
		job.done(s.read(job.layer, job.expert, job.dst))
	}
}

// read fills the six parts of one expert.
func (s *expertStore) read(layer, expert int, dst [expertParts][]byte) error {
	var n int64
	for i, t := range s.layers[layer].tensors() {
		if err := t.read(expert, dst[i]); err != nil {
			return fmt.Errorf("read layer %d expert %d from %s: %w", layer, expert, t.file.path, err)
		}
		n += t.stride
	}
	s.bytesRead.Add(n)
	s.reads.Add(1)
	return nil
}

// submit queues a read; done runs on a reader goroutine.
func (s *expertStore) submit(layer, expert int, dst [expertParts][]byte, done func(error)) {
	s.jobs <- expertReadJob{layer: layer, expert: expert, dst: dst, done: done}
}

// readAll reads experts in parallel and waits for all of them.
func (s *expertStore) readAll(layer int, experts []int, dsts [][expertParts][]byte) error {
	var wg sync.WaitGroup
	errs := make([]error, len(experts))
	for i, e := range experts {
		wg.Add(1)
		s.submit(layer, e, dsts[i], func(err error) {
			errs[i] = err
			wg.Done()
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// split cuts buf into the six parts of one expert of a layer.
func (s *expertStore) split(layer int, buf []byte) (parts [expertParts][]byte) {
	var at int64
	for i, t := range s.layers[layer].tensors() {
		parts[i] = buf[at : at+t.stride : at+t.stride]
		at += t.stride
	}
	return parts
}

func (s *expertStore) Close() {
	s.closeOnce.Do(func() {
		if s.jobs != nil {
			close(s.jobs)
			s.workers.Wait()
		}
		for _, f := range s.files {
			f.f.Close()
		}
	})
}
