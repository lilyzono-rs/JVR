"""Convert the 36-layer Qwen2.5-3B Mini PEFT LoRA to a standalone llama.cpp adapter."""
import argparse
import json
from pathlib import Path

PROJECTIONS = {'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k',
               'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
               'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down'}


def convert(source, output):
    import gguf
    import numpy as np
    from safetensors.numpy import load_file
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((source / 'adapter_config.json').read_text(encoding='utf-8'))
    if (cfg['base_model_name_or_path'] != 'Qwen/Qwen2.5-3B-Instruct' or cfg['peft_type'] != 'LORA'
            or any(cfg.get(k) for k in ('use_dora', 'use_rslora', 'alpha_pattern', 'rank_pattern', 'fan_in_fan_out'))):
        raise ValueError('Expected standard Qwen2.5-3B Mini LoRA')
    tensors = load_file(source / 'adapter_model.safetensors')
    writer = gguf.GGUFWriter(output, 'qwen2')
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string('adapter.type', 'lora')
    writer.add_float32('adapter.lora.alpha', float(cfg['lora_alpha']))
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    for layer in range(36):
        for src, dst in PROJECTIONS.items():
            for side in 'AB':
                key = f'base_model.model.model.layers.{layer}.{src}.lora_{side}.weight'
                tensor = tensors.pop(key).astype(np.float16)
                if tensor.ndim != 2 or tensor.shape[int(side == 'B')] != cfg['r'] or not np.isfinite(tensor).all():
                    raise ValueError(key)
                writer.add_tensor(f'blk.{layer}.{dst}.weight.lora_{side.lower()}', tensor)
    if tensors:
        raise ValueError('Unexpected tensors in PEFT checkpoint')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('adapter_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    convert(args.adapter_dir, args.out)
