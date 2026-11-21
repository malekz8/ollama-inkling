package inkling2

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

// The route trace (OLLAMA_INKLING_ROUTE_TRACE=<path>) records the model's
// routing of every token row at every MoE visit, for offline analysis with
// runs/trace_tools.py. All values are little endian.
//
// Header (32 + 4*layers bytes):
//
//	0  [4]byte  magic "IKRT"
//	4  uint16   version (1)
//	6  uint16   header size
//	8  uint16   record size (20 + 5*top_k)
//	10 uint16   top_k
//	12 uint16   experts
//	14 uint16   layers
//	16 uint16   loop passes (1 without a loop)
//	18 uint16   loop start layer (0xffff without a loop)
//	20 uint16   loop end layer (exclusive)
//	22 uint16   mode when the file was created (0 fast, 1 exact, 2 threshold)
//	24 float32  route_scale
//	28 uint32   reserved (0)
//	32 [layers]uint32 bytes of one expert of each layer
//
// Record (record size bytes), one per (token row, MoE visit), in execution
// order (visits of a forward in plan order, rows in order within a visit):
//
//	0  uint32   seq: sequence id (a new id whenever a batch row's offset does not
//	            continue the previous forward of that row)
//	4  uint32   pos: position of the token in its sequence
//	8  uint32   forward: forward counter since the cache opened
//	12 uint8    layer
//	13 uint8    pass (loop pass, 0 outside the core)
//	14 uint8    batch row
//	15 uint8    flags: bit 0 the visit was routed among resident experts (fast
//	            mode); bits 1-2 the mode (0 fast, 1 exact, 2 threshold)
//	16 uint8    resident bits: bit j set when route j's expert was resident at
//	            routing time (before any read)
//	17 uint8    kept bits: bit j set when route j ran on its own expert
//	            (resident or read); clear when dropped or substituted
//	18 uint16   rows of this sequence in the forward (1 for decode steps)
//	20 [top_k]uint8   expert ids, heaviest first
//	20+top_k [top_k]float32 normalized weights (sum 1; multiply by route_scale
//	            for the weights the model applies)
//
// Records are the true top-k (the model's choice), also in fast mode. Tracing
// reads the routes on the CPU, so visits that otherwise run without a sync
// (fully resident layers, fast mode) synchronize; results are unchanged.
// An existing trace with the same header is appended to.
type routeTrace struct {
	path   string
	f      *os.File
	w      *bufio.Writer
	topK   int
	mode   expertMode
	record []byte

	forward  uint32
	nextSeq  uint32
	rowSeq   []uint32 // sequence id of each batch row
	rowEnd   []int32  // position after the row's last forward
	offsets  []int32
	tokens   int
	sorted   []int
	resident []bool
	keep     []bool
}

const (
	routeTraceMagic      = "IKRT"
	routeTraceVersion    = 1
	routeTraceHeaderBase = 32
)

func routeTraceRecordSize(topK int) int { return 20 + 5*topK }

func routeTraceHeader(c textConfig, passes int, mode expertMode, perExpert []int64) []byte {
	var b bytes.Buffer
	b.WriteString(routeTraceMagic)
	loopStart, loopEnd := 0xffff, 0
	if c.Loop != nil {
		loopStart, loopEnd = c.Loop.Start, c.Loop.End
	}
	for _, v := range []int{routeTraceVersion, routeTraceHeaderBase + 4*c.NumLayers, routeTraceRecordSize(c.TopK), c.TopK, c.Experts, c.NumLayers, passes, loopStart, loopEnd, int(mode)} {
		binary.Write(&b, binary.LittleEndian, uint16(v))
	}
	binary.Write(&b, binary.LittleEndian, c.RouteScale)
	binary.Write(&b, binary.LittleEndian, uint32(0))
	for _, n := range perExpert {
		binary.Write(&b, binary.LittleEndian, uint32(n))
	}
	return b.Bytes()
}

func openRouteTrace(path string, c textConfig, passes int, mode expertMode, perExpert []int64) (*routeTrace, error) {
	if c.Experts > 256 || c.TopK > 8 || c.NumLayers > 255 || passes > 255 {
		return nil, fmt.Errorf("the trace format holds at most 256 experts, top-8, 255 layers and passes")
	}
	header := routeTraceHeader(c, passes, mode, perExpert)
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	if info.Size() == 0 {
		if _, err := f.Write(header); err != nil {
			f.Close()
			return nil, err
		}
	} else {
		old := make([]byte, len(header))
		if _, err := io.ReadFull(f, old); err != nil {
			f.Close()
			return nil, fmt.Errorf("read existing trace header: %w", err)
		}
		// The creation mode may differ; everything else must match.
		if !bytes.Equal(old[:22], header[:22]) || !bytes.Equal(old[24:], header[24:]) {
			f.Close()
			return nil, errors.New("existing trace was written for another model; use a new path")
		}
		if _, err := f.Seek(0, io.SeekEnd); err != nil {
			f.Close()
			return nil, err
		}
	}
	return &routeTrace{path: path, f: f, w: bufio.NewWriterSize(f, 1<<20), topK: c.TopK, mode: mode, record: make([]byte, routeTraceRecordSize(c.TopK))}, nil
}

// beginForward notes the positions of a forward's rows: batch row b holds
// tokens positions starting at offsets[b].
func (t *routeTrace) beginForward(offsets []int32, rows, tokens int) {
	t.forward++
	t.offsets, t.tokens = offsets, tokens
	for len(t.rowSeq) < rows {
		t.rowSeq = append(t.rowSeq, 0)
		t.rowEnd = append(t.rowEnd, -1)
	}
	for b := range rows {
		offset := int32(0)
		if b < len(offsets) {
			offset = offsets[b]
		}
		if offset != t.rowEnd[b] {
			t.rowSeq[b] = t.nextSeq
			t.nextSeq++
		}
		t.rowEnd[b] = offset + int32(tokens)
	}
}

// add writes one visit: ids and weights are [rows*topK] in routing order,
// resident and keep are per route.
func (t *routeTrace) add(layer, pass int, fast bool, ids []int32, weights []float32, resident, keep []bool) {
	k := t.topK
	rec := t.record
	for row := range len(ids) / k {
		b, tok := 0, row
		if t.tokens > 0 {
			b, tok = row/t.tokens, row%t.tokens
		}
		var seq uint32
		pos := int32(tok)
		if b < len(t.rowSeq) {
			seq = t.rowSeq[b]
		}
		if b < len(t.offsets) {
			pos += t.offsets[b]
		}
		route := ids[row*k : (row+1)*k]
		w := weights[row*k : (row+1)*k]
		var sum float64
		for _, v := range w {
			sum += float64(v)
		}
		t.sorted = t.sorted[:0]
		for j := range k {
			t.sorted = append(t.sorted, j)
		}
		slices.SortStableFunc(t.sorted, func(a, b int) int { return cmp.Compare(w[b], w[a]) })
		var residentBits, keptBits uint8
		for rank, j := range t.sorted {
			if resident[row*k+j] {
				residentBits |= 1 << rank
			}
			if keep[row*k+j] {
				keptBits |= 1 << rank
			}
			rec[20+rank] = uint8(route[j])
			binary.LittleEndian.PutUint32(rec[20+k+4*rank:], math.Float32bits(float32(float64(w[j])/max(sum, 1e-30))))
		}
		flags := uint8(t.mode) << 1
		if fast {
			flags |= 1
		}
		binary.LittleEndian.PutUint32(rec[0:], seq)
		binary.LittleEndian.PutUint32(rec[4:], uint32(pos))
		binary.LittleEndian.PutUint32(rec[8:], t.forward)
		rec[12], rec[13], rec[14], rec[15] = uint8(layer), uint8(pass), uint8(min(b, 255)), flags
		rec[16], rec[17] = residentBits, keptBits
		binary.LittleEndian.PutUint16(rec[18:], uint16(min(t.tokens, math.MaxUint16)))
		t.w.Write(rec)
	}
}

func (t *routeTrace) flush() error { return t.w.Flush() }

func (t *routeTrace) close() error {
	err := t.w.Flush()
	if cerr := t.f.Close(); err == nil {
		err = cerr
	}
	return err
}
