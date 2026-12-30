#!/usr/bin/env bash
set -e

out="tmp/check.txt"
mkdir -p tmp
echo "" > "$out"

python verify_positional_heads.py
python verify_output_projections.py
python verify_attn_y_bwd.py
python verify_attn_replay.py
python verify_attn_dq.py
python verify_attn_dkv.py
python verify_attn_qkv_bwd.py
python verify_ffn_dw_y.py
python verify_ffn_df.py
python verify_ffn_dw_f.py
python verify_ffn_dx.py
python verify_i8_tensor.py tmp/block_torch/q_i8.safetensors tmp/block_rust/q_i8.safetensors >> "$out"
python verify_i8_tensor.py tmp/block_torch/kv_i8.safetensors tmp/block_rust/kv_i8.safetensors >> "$out"
python verify_tensor.py tmp/block_torch/kv_rrms_f32.safetensors tmp/block_rust/kv_rrms_f32.safetensors >> "$out"
python verify_i8_tensor.py tmp/block_torch/attn_out_i8.safetensors tmp/block_rust/attn_out_i8.safetensors >> "$out"
python verify_tensor.py tmp/block_torch/attn_m_f32.safetensors tmp/block_rust/attn_m_f32.safetensors >> "$out"
python verify_tensor.py tmp/block_torch/attn_y_f8.safetensors tmp/block_rust/attn_y_f8.safetensors >> "$out"
python verify_tensor.py tmp/block_torch/ffn_f_f8.safetensors tmp/block_rust/ffn_f_f8.safetensors >> "$out"
python verify_tensor.py tmp/block_torch/ffn_y_f8.safetensors tmp/block_rust/ffn_y_f8.safetensors >> "$out"

if ! diff -u expected.txt "$out"; then
	echo "ERROR: tensor check output differs from expected.txt"
	echo "Full output is in $out"
	exit 1
fi

echo "OK: tensor check output matches expected.txt"
