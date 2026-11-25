package mlx

// #include "generated.h"
import "C"

import (
	"fmt"
	"unsafe"
)

// FromBytes copies raw little-endian element bytes into a new array of the
// given dtype and shape. It avoids the per-element encoding of FromValues for
// payloads read straight from a file.
func FromBytes(data []byte, dtype DType, shape ...int) *Array {
	if len(shape) == 0 {
		panic("shape must be provided for non-scalar tensors")
	}
	n := 1
	cShape := make([]C.int, len(shape))
	for i, d := range shape {
		n *= d
		cShape[i] = C.int(d)
	}
	if want := n * int(C.mlx_dtype_size(C.mlx_dtype(dtype))); want != len(data) || want == 0 {
		panic(fmt.Sprintf("mlx: FromBytes has %d bytes for %v %v (%d)", len(data), dtype, shape, want))
	}
	out := New("FROM_BYTES")
	out.ctx = mlxCheck(C.mlx_array_new_data(unsafe.Pointer(&data[0]), unsafe.SliceData(cShape), C.int(len(cShape)), C.mlx_dtype(dtype)))
	return out
}

// Depends returns copies of inputs whose evaluation also evaluates deps.
func Depends(inputs, deps []*Array) []*Array {
	in := mlxCheck(C.mlx_vector_array_new())
	defer freeVectorArray(in)
	for _, a := range inputs {
		mlxCheck(C.mlx_vector_array_append_value(in, a.ctx))
	}
	dv := mlxCheck(C.mlx_vector_array_new())
	defer freeVectorArray(dv)
	for _, a := range deps {
		mlxCheck(C.mlx_vector_array_append_value(dv, a.ctx))
	}
	res := mlxCheck(C.mlx_vector_array_new())
	defer freeVectorArray(res)
	mlxCheck(C.mlx_depends(&res, in, dv))
	outputs := make([]*Array, len(inputs))
	for i := range outputs {
		outputs[i] = New("DEPENDS")
		mlxCheck(C.mlx_vector_array_get(&outputs[i].ctx, res, C.size_t(i)))
	}
	return outputs
}

// Available reports whether an evaluated array's data is ready, without
// waiting for the stream that computes it.
func (t *Array) Available() bool {
	var res C.bool
	mlxCheck(C._mlx_array_is_available(&res, t.ctx))
	return bool(res)
}

// Bytes copies an evaluated array's raw element bytes.
func (t *Array) Bytes() []byte {
	Eval(t)
	n := t.NumBytes()
	out := make([]byte, n)
	if n == 0 {
		return out
	}
	data := mlxCheck(C.mlx_array_data_uint8(t.ctx))
	copy(out, unsafe.Slice((*byte)(unsafe.Pointer(data)), n))
	return out
}

// DataPointer returns the address of an evaluated array's buffer, for
// diagnostics such as checking that an update ran in place.
func (t *Array) DataPointer() uintptr {
	Eval(t)
	return uintptr(unsafe.Pointer(mlxCheck(C.mlx_array_data_uint8(t.ctx))))
}

// HostView returns a writable view of an evaluated, row-contiguous array's
// bytes in unified memory, or nil when the array is not row-contiguous. The
// caller must make sure no queued or running GPU work uses the array while it
// writes (synchronize the stream first) and that no other array shares the
// buffer; MLX does not see the write.
func (t *Array) HostView() []byte {
	Eval(t)
	var contiguous C.bool
	mlxCheck(C._mlx_array_is_row_contiguous(&contiguous, t.ctx))
	n := t.NumBytes()
	if !bool(contiguous) || n == 0 {
		return nil
	}
	data := mlxCheck(C.mlx_array_data_uint8(t.ctx))
	return unsafe.Slice((*byte)(unsafe.Pointer(data)), n)
}
