#!/usr/bin/env python3
"""Generate detailed analysis report from the comparison results."""

import gguf
import numpy as np
from pathlib import Path

# Load models
custom_model = gguf.GGUFReader("CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf")
base_model = gguf.GGUFReader(".cache/models--bartowski--Mistral-Nemo-Instruct-2407-GGUF/snapshots/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf")

# Calculate all differences
differences = {}
for custom_tensor, base_tensor in zip(custom_model.tensors, base_model.tensors):
    diff = np.mean(np.abs(custom_tensor.data - base_tensor.data))
    differences[custom_tensor.name] = float(diff)

# Sort by difference
sorted_diffs = sorted(differences.items(), key=lambda x: x[1], reverse=True)

# Calculate statistics
diffs_array = np.array(list(differences.values()))
mean_diff = np.mean(diffs_array)
median_diff = np.median(diffs_array)
std_diff = np.std(diffs_array)
min_diff = np.min(diffs_array)
max_diff = np.max(diffs_array)

# Categorize layers
attention_layers = {k: v for k, v in differences.items() if 'attn' in k}
ffn_layers = {k: v for k, v in differences.items() if 'ffn' in k}
other_layers = {k: v for k, v in differences.items() if 'attn' not in k and 'ffn' not in k}

# Analyze by block (layer depth)
blocks = {}
for name, diff in differences.items():
    if 'blk.' in name:
        block_num = int(name.split('blk.')[1].split('.')[0])
        if block_num not in blocks:
            blocks[block_num] = []
        blocks[block_num].append(diff)

block_means = {k: np.mean(v) for k, v in sorted(blocks.items())}

print("=" * 80)
print("FINE-TUNING ANALYSIS REPORT")
print("CWC-Mistral-Nemo-12B-V2 vs Mistral-Nemo-Instruct-2407 (Base)")
print("=" * 80)
print()

print("OVERALL STATISTICS")
print("-" * 80)
print(f"Total tensors analyzed: {len(differences)}")
print(f"Mean absolute difference: {mean_diff:.5f}")
print(f"Median absolute difference: {median_diff:.5f}")
print(f"Std deviation: {std_diff:.5f}")
print(f"Min difference: {min_diff:.5f}")
print(f"Max difference: {max_diff:.5f}")
print()

print("LAYER TYPE BREAKDOWN")
print("-" * 80)
print(f"Attention layers modified: {len(attention_layers)} (avg diff: {np.mean(list(attention_layers.values())):.5f})")
print(f"FFN layers modified: {len(ffn_layers)} (avg diff: {np.mean(list(ffn_layers.values())):.5f})")
print(f"Other layers modified: {len(other_layers)} (avg diff: {np.mean(list(other_layers.values())):.5f})")
print()

print("DEPTH ANALYSIS (Average difference by block/layer)")
print("-" * 80)
for block_num in sorted(block_means.keys())[:10]:
    print(f"Block {block_num:2d}: {block_means[block_num]:.5f}")
print("...")
for block_num in sorted(block_means.keys())[-10:]:
    print(f"Block {block_num:2d}: {block_means[block_num]:.5f}")
print()

print("TOP 30 MOST MODIFIED TENSORS")
print("-" * 80)
for i, (name, diff) in enumerate(sorted_diffs[:30], 1):
    print(f"{i:2d}. {name:50s} | {diff:.5f}")
print()

print("LEAST MODIFIED TENSORS (Bottom 10)")
print("-" * 80)
for i, (name, diff) in enumerate(sorted_diffs[-10:], 1):
    print(f"{i:2d}. {name:50s} | {diff:.5f}")
print()

print("=" * 80)
print("FINE-TUNING STRATEGY ASSESSMENT")
print("=" * 80)

# Determine tuning strategy
early_blocks_avg = np.mean([block_means[i] for i in range(5) if i in block_means])
late_blocks_avg = np.mean([block_means[i] for i in range(35, 40) if i in block_means])
middle_blocks_avg = np.mean([block_means[i] for i in range(15, 25) if i in block_means])

print(f"Early layers (0-4) avg: {early_blocks_avg:.5f}")
print(f"Middle layers (15-24) avg: {middle_blocks_avg:.5f}")
print(f"Late layers (35-39) avg: {late_blocks_avg:.5f}")
print()

# Determine if attention-focused
attn_q = [v for k, v in differences.items() if 'attn_q' in k]
attn_k = [v for k, v in differences.items() if 'attn_k' in k]
attn_v = [v for k, v in differences.items() if 'attn_v' in k]
attn_out = [v for k, v in differences.items() if 'attn_output' in k]

print(f"Attention Q projections avg: {np.mean(attn_q):.5f}")
print(f"Attention K projections avg: {np.mean(attn_k):.5f}")
print(f"Attention V projections avg: {np.mean(attn_v):.5f}")
print(f"Attention output projections avg: {np.mean(attn_out):.5f}")
print()

if max_diff / median_diff > 5:
    print("ASSESSMENT: Heavy modifications detected across multiple layers")
    print("Strategy appears to be: FULL FINE-TUNE or EXTENSIVE LoRA")
else:
    print("ASSESSMENT: Moderate modifications")
    print("Strategy appears to be: TARGETED FINE-TUNE")

if early_blocks_avg > late_blocks_avg * 1.2:
    print("Early layers show significantly more modification than late layers")
    print("This is UNUSUAL - most fine-tunes focus on late layers")
elif late_blocks_avg > early_blocks_avg * 1.2:
    print("Late layers show more modification - typical fine-tuning pattern")
else:
    print("Modifications distributed relatively evenly across depth")

print()
print("=" * 80)
