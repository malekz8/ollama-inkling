# Inkling-2-Mini in the Ollama fork: findings (2026-11-21)

Fork: `ollama-inkling/` at tag v0.40.17, branch `inkling-ssd`. Model: `~/models/Inkling-2-Mini-oQ2.5e-mtp`
(mlx-community, made by oMLX v0.8.1 "oQ", all files sha256-checked against the Hub).

## Model sizes (oQ2.5e, measured from the safetensors headers)
- Experts: 8.45 GB in all; 128 experts x 24 layers = 3,072. Per expert 2.49 MB (2-bit layers 3-5, 20, 22)
  or 2.82 MB (mixed 2/3-bit, the other 19 layers). Per layer 319-361 MB.
- Everything else (text): 1.82 GB (attention, embedding and lm_head 8-bit g64, norms, router fp32).
  Vision tower 0.64 GB bf16, never loaded. `mtp.safetensors` 636 MB bf16 (same bytes as the oQ3e repo's).
- RAM cap 8.5 GB total (user, 2026-11-20; kept 2026-11-21) -> roughly 2,150 experts resident (~70%),
  vs ~1,650 (~54%) for oQ3e.

## What stock v0.40.17 supports
- `mlxrunner/model/inkling2/` reads only the publisher layout (`model.llm.*`): experts as NVFP4
  (`*_weight`, `_scale`, `_amax`, `_outer_scale_denominator`), MXFP8 or plain bf16. No affine experts,
  no mlx-community names. `experts.go` has fast NVFP4 paths (GatherNVFP4QMV/QMM, compiled epilogue).
- Draft/MTP path exists: `draft.go`, `mlxrunner/mtp.go`, `speculate*.go`.
- Generic affine support exists in `mlxrunner/nn` (QuantizedLinear, QuantizedEmbedding) and other MoE
  models use `mlx.GatherQMM` with affine.

## oQ layout -> publisher layout (from omlx v0.8.1 `omlx/patches/inkling2/oq_layout.py`, `loader.py`)
All steps are invertible (concat / reshape / transpose / cast), then oQ quantizes affine (g64).
- `model.embed.*` = `model.llm.embed` (8-bit), `lm_head.*` = `model.llm.unembed` (6-bit), `model.norm`,
  `model.embed_norm`, `model.final_input.query` = `attn_res.output_query` (fp32, [1,H]).
- `model.layers.{i}.attn_input.query` = `attn_res.attn_queries.{i-1}`; `mlp_input.query` = `mlp_queries.{i}`.
- Local (sliding) layers: `attn.in_proj` = rows concat [wq_du, wk_dv, wv_dv, wr_du, gate_attn, attn_sink_proj];
  `attn.k_conv` / `v_conv` = k/v_sconv.weight reshaped [-1, kernel]; `attn_norm`.
- Global layers (5, 11, 17, 23): `attn.q_proj` = [wq_du, wr_du, gate_attn, attn_sink_proj];
  `attn.k_proj` = [wk_dv, k_sconv.weight_proj]; `attn.v_proj` = [wv_dv, v_sconv.weight_proj];
  `attn.k_static` / `v_static` = static_w; q/k/v_input_norm.
- All layers: `attn.o_proj` = wo_ud; `attn.q_scale` / `r_scale` = q_l2_clip.scale / rel_l2_clip.scale;
  `attn.rel_proj` = rel_logits_proj.proj; `attn_conv` / `mlp_conv` = sconv weights [H, kernel];
  `mlp.router_weight` / `router_bias` = mlp.gate.weight / bias (fp32); experts `w13` / `w2` (row order
  unchanged, so gate/up stay interleaved even/odd).
- Core layers 6-17: `loop_down` = stack over (attn, k, v, mlp) of down [r, 2H] -> [2, H, r];
  `loop_gain_forget` = stack of concat[gain.T, forget.T] ([r, 2H]); `loop_message.query` = rows
  [q[2i], kv[2i], kv[2i+1], q[2i+1]].
- Splitting a quantized row-concat is exact: affine groups run along the input axis, so rows split cleanly.

## Plan changes this causes
- Step 2 grows: add an oQ-layout loader (`weights_oq.go`) plus an affine expert path (GatherQMM affine,
  2/3-bit g64, per-layer bits from config.json `quantization`). The NVFP4 fast paths stay for the library model.
- Reference for the identity test: oMLX's Inkling model (`omlx/patches/inkling2/model.py`), since it is
  the code that produced and runs this checkpoint. Installing it (or the mlx-lm PR branch) into a venv was
  blocked by the auto-mode classifier on 2026-11-21; needs the user's decision.

## Import test (2026-11-21, fork binary)
- `ollama create inkling2-mini:oq25e` with `FROM ~/models/Inkling-2-Mini-oQ2.5e-mtp` works on stock v0.40.17
  ("preserving source quantization", 886 tensor blobs + 6 json). NOTE: the CLI does safetensors imports
  itself, so OLLAMA_MODELS must be set for the CLI process, not only the server. This import went into the
  real store `~/.ollama/models` (manifest `manifests-v2/ollama.com/library/inkling2-mini/oq25e`).
- Stored form: one blob per quantized weight with `X.weight` (U32), `X.weight.scale`, `X.weight.bias`
  (BF16, g64); no per-tensor metadata, bits come from shapes. Examples: experts w13 [128,2304,144] = 2-bit,
  w2 [128,2304,72] = 2-bit (layer 3); attn.in_proj [8600,576] = 8-bit; embed / lm_head [201024,576] = 8-bit.
- `mtp.safetensors` was NOT imported (0 draft tensors). Vision tensors were (422), loader must skip them.
