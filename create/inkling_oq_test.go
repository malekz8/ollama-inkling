package create

import (
	"bytes"
	"context"
	"path/filepath"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

// oQ4e keeps the publisher's NVFP4 experts as MLX nvfp4 banks: packed U32
// codes, U8 (E4M3) block scales and one FP32 global scale per expert, with
// no affine biases. The import must keep the codes and scales together and
// the global scale under the bank's own name, where the runtime looks for it.
func TestInkling2OQNVFP4BankImport(t *testing.T) {
	bank := "model.layers.0.mlp.experts.w13"
	codes := make([]byte, 2*2*4) // 2 experts, 2 rows, 1 U32 word (8 columns)
	for i := range codes {
		codes[i] = byte(i*13 + 1)
	}
	tensors := []*st.TensorData{
		st.NewTensorDataFromBytes(bank+".weight", "U32", []int32{2, 2, 1}, codes),
		st.NewTensorDataFromBytes(bank+".scales", "U8", []int32{2, 2, 1}, []byte{56, 57, 58, 59}),
		st.NewTensorDataFromBytes(bank+".global_scale", "F32", []int32{2}, encodeFloat32s(3, 5)),
		st.NewTensorDataFromBytes("model.layers.0.mlp.router_weight", "F32", []int32{2, 8}, make([]byte, 64)),
	}
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["Inkling2LoopForConditionalGeneration"],"text_config":{"model_max_length":32768},`+
		`"quantization":{"group_size":64,"bits":4,"mode":"affine","model.layers.0.mlp.experts.w13":{"bits":4,"group_size":16,"mode":"nvfp4"}}}`)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), tensors)
	store := newCaptureStore()
	writeManifest := func(context.Context, string, ManifestInfo) error { return nil }
	if err := Create(t.Context(), "inkling2", dir, testPipelineOptions(), store, writeManifest, func(string) {}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{bank + ".weight", bank + ".global_scale"} {
		if _, ok := store.blobs[want]; !ok {
			t.Errorf("missing blob %s; got %v", want, store.names())
		}
	}
	if _, ok := store.blobs[bank+".scales"]; ok {
		t.Errorf("scales imported on their own instead of with the codes")
	}
	if !bytes.Contains(store.blobs[bank+".weight"], []byte(`"`+bank+`.weight.scale"`)) {
		t.Errorf("the codes blob does not carry the block scales")
	}
}
