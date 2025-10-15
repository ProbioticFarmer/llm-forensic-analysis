#!/usr/bin/env python3
"""Deep forensic analysis of fine-tuning method."""

import gguf
import numpy as np
from collections import defaultdict
import json

print("=" * 80)
print("FORENSIC FINE-TUNING ANALYSIS")
print("=" * 80)
print()

# Load models
print("Loading models...")
custom_model = gguf.GGUFReader("CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf")
base_model = gguf.GGUFReader(".cache/models--bartowski--Mistral-Nemo-Instruct-2407-GGUF/snapshots/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf")

print("\n" + "=" * 80)
print("1. METADATA EXAMINATION")
print("=" * 80)

print("\nCustom Model Metadata:")
print("-" * 40)
for field in custom_model.fields.values():
    if hasattr(field, 'parts'):
        for part in field.parts:
            print(f"{field.name}: {part}")
    else:
        print(f"{field.name}: {field.value if hasattr(field, 'value') else 'N/A'}")

print("\n\nBase Model Metadata:")
print("-" * 40)
for field in base_model.fields.values():
    if hasattr(field, 'parts'):
        for part in field.parts:
            print(f"{field.name}: {part}")
    else:
        print(f"{field.name}: {field.value if hasattr(field, 'value') else 'N/A'}")

print("\n" + "=" * 80)
print("2. TENSOR MODIFICATION PATTERN ANALYSIS")
print("=" * 80)

# Calculate all differences
differences = {}
tensor_shapes = {}
for custom_tensor, base_tensor in zip(custom_model.tensors, base_model.tensors):
    diff = np.mean(np.abs(custom_tensor.data - base_tensor.data))
    differences[custom_tensor.name] = float(diff)
    tensor_shapes[custom_tensor.name] = custom_tensor.data.shape

# Group by component type
component_diffs = defaultdict(list)
for name, diff in differences.items():
    if 'attn_q' in name:
        component_diffs['attn_q'].append(diff)
    elif 'attn_k' in name:
        component_diffs['attn_k'].append(diff)
    elif 'attn_v' in name:
        component_diffs['attn_v'].append(diff)
    elif 'attn_output' in name:
        component_diffs['attn_output'].append(diff)
    elif 'ffn_up' in name:
        component_diffs['ffn_up'].append(diff)
    elif 'ffn_down' in name:
        component_diffs['ffn_down'].append(diff)
    elif 'ffn_gate' in name:
        component_diffs['ffn_gate'].append(diff)
    elif 'attn_norm' in name:
        component_diffs['attn_norm'].append(diff)
    elif 'ffn_norm' in name:
        component_diffs['ffn_norm'].append(diff)

print("\nComponent-wise Statistics:")
print("-" * 40)
for comp, diffs in sorted(component_diffs.items()):
    arr = np.array(diffs)
    print(f"\n{comp}:")
    print(f"  Count: {len(diffs)}")
    print(f"  Mean: {np.mean(arr):.5f}")
    print(f"  Std: {np.std(arr):.5f}")
    print(f"  Min: {np.min(arr):.5f}")
    print(f"  Max: {np.max(arr):.5f}")
    print(f"  Median: {np.median(arr):.5f}")
    print(f"  Variance: {np.var(arr):.5f}")

print("\n" + "=" * 80)
print("3. LORA SIGNATURE DETECTION")
print("=" * 80)

# LoRA typically modifies Q, K, V, and sometimes output projections
# with relatively uniform patterns across layers
qkv_diffs = []
other_diffs = []

for name, diff in differences.items():
    if any(x in name for x in ['attn_q', 'attn_k', 'attn_v', 'attn_output']):
        qkv_diffs.append(diff)
    else:
        qkv_diffs_arr = np.array(qkv_diffs) if qkv_diffs else np.array([0])
        other_diffs.append(diff)

qkv_diffs_arr = np.array(qkv_diffs)
other_diffs_arr = np.array(other_diffs)

print(f"\nQKV+Output avg modification: {np.mean(qkv_diffs_arr):.5f}")
print(f"Other layers avg modification: {np.mean(other_diffs_arr):.5f}")
print(f"Ratio (QKV/Other): {np.mean(qkv_diffs_arr) / np.mean(other_diffs_arr):.2f}x")

# Check variance consistency (LoRA typically has consistent variance)
print(f"\nQKV coefficient of variation: {np.std(qkv_diffs_arr) / np.mean(qkv_diffs_arr):.3f}")
print(f"Other coefficient of variation: {np.std(other_diffs_arr) / np.mean(other_diffs_arr):.3f}")

# LoRA signature: QKV modified much more than FFN, consistent variance
if np.mean(qkv_diffs_arr) > np.mean(other_diffs_arr) * 1.5:
    print("\n⚠️  STRONG LORA SIGNATURE: QKV layers disproportionately modified")
else:
    print("\n✓ NOT TYPICAL LORA: Modifications more evenly distributed")

print("\n" + "=" * 80)
print("4. LAYER DEPTH GRADIENT ANALYSIS")
print("=" * 80)

# Extract block-wise patterns
blocks = defaultdict(lambda: {'attn': [], 'ffn': [], 'all': []})
for name, diff in differences.items():
    if 'blk.' in name:
        block_num = int(name.split('blk.')[1].split('.')[0])
        blocks[block_num]['all'].append(diff)
        if 'attn' in name and 'norm' not in name:
            blocks[block_num]['attn'].append(diff)
        elif 'ffn' in name and 'norm' not in name:
            blocks[block_num]['ffn'].append(diff)

print("\nPer-Block Average Modifications:")
print("-" * 40)
print(f"{'Block':<8} {'All':<12} {'Attention':<12} {'FFN':<12}")
print("-" * 40)

for block_num in sorted(blocks.keys()):
    all_avg = np.mean(blocks[block_num]['all'])
    attn_avg = np.mean(blocks[block_num]['attn']) if blocks[block_num]['attn'] else 0
    ffn_avg = np.mean(blocks[block_num]['ffn']) if blocks[block_num]['ffn'] else 0
    print(f"{block_num:<8} {all_avg:<12.5f} {attn_avg:<12.5f} {ffn_avg:<12.5f}")

# Calculate gradient (change across depth)
block_avgs = [np.mean(blocks[i]['all']) for i in sorted(blocks.keys())]
gradient = np.gradient(block_avgs)

print(f"\nDepth gradient analysis:")
print(f"  Early layers (0-9) avg: {np.mean(block_avgs[:10]):.5f}")
print(f"  Middle layers (10-29) avg: {np.mean(block_avgs[10:30]):.5f}")
print(f"  Late layers (30-39) avg: {np.mean(block_avgs[30:]):.5f}")
print(f"  Max gradient: {np.max(np.abs(gradient)):.5f} at block {np.argmax(np.abs(gradient))}")

if np.mean(block_avgs[-5:]) > np.mean(block_avgs[:5]) * 1.2:
    print("\n  Pattern: LATE-LAYER FOCUS (typical of instruction tuning)")
elif np.mean(block_avgs[:5]) > np.mean(block_avgs[-5:]) * 1.2:
    print("\n  Pattern: EARLY-LAYER FOCUS (unusual, suggests deep representation changes)")
else:
    print("\n  Pattern: UNIFORM DEPTH (full fine-tune or aggressive training)")

print("\n" + "=" * 80)
print("5. MODIFICATION UNIFORMITY TEST")
print("=" * 80)

# Check if modifications are suspiciously uniform (might indicate merged LoRA)
same_type_tensors = defaultdict(list)
for name, diff in differences.items():
    # Extract tensor type (without block number)
    if 'blk.' in name:
        tensor_type = '.'.join(name.split('.')[2:])
        same_type_tensors[tensor_type].append(diff)

print("\nVariation within same tensor types across blocks:")
print("-" * 40)
for tensor_type, diffs in sorted(same_type_tensors.items()):
    if len(diffs) > 5:  # Only show types that appear multiple times
        arr = np.array(diffs)
        cv = np.std(arr) / np.mean(arr) if np.mean(arr) > 0 else 0
        print(f"{tensor_type:<30} CV: {cv:.3f} (mean: {np.mean(arr):.3f})")

print("\n" + "=" * 80)
print("6. ZERO/MINIMAL MODIFICATION ANALYSIS")
print("=" * 80)

# Find layers with zero or near-zero modification
zero_thresh = 0.001
minimal_thresh = 1.0

zero_mods = [(name, diff) for name, diff in differences.items() if diff < zero_thresh]
minimal_mods = [(name, diff) for name, diff in differences.items() if zero_thresh <= diff < minimal_thresh]
significant_mods = [(name, diff) for name, diff in differences.items() if diff >= minimal_thresh]

print(f"\nZero modifications (< {zero_thresh}): {len(zero_mods)}")
print(f"Minimal modifications ({zero_thresh}-{minimal_thresh}): {len(minimal_mods)}")
print(f"Significant modifications (>= {minimal_thresh}): {len(significant_mods)}")
print(f"\nPercentage of layers significantly modified: {len(significant_mods)/len(differences)*100:.1f}%")

if zero_mods:
    print(f"\nZero-modified tensors:")
    for name, diff in zero_mods[:20]:
        print(f"  {name}: {diff:.6f}")

print("\n" + "=" * 80)
print("7. FORENSIC ASSESSMENT")
print("=" * 80)

# Determine most likely method
print("\nTraining Method Indicators:")
print("-" * 40)

indicators = {}

# 1. Check for LoRA signature
qkv_ratio = np.mean(qkv_diffs_arr) / np.mean(other_diffs_arr)
if qkv_ratio > 2.0:
    indicators['LoRA'] = f"STRONG ({qkv_ratio:.1f}x QKV bias)"
elif qkv_ratio > 1.5:
    indicators['LoRA'] = f"MODERATE ({qkv_ratio:.1f}x QKV bias)"
else:
    indicators['LoRA'] = f"WEAK ({qkv_ratio:.1f}x QKV bias)"

# 2. Check modification coverage
coverage = len(significant_mods) / len(differences) * 100
if coverage > 80:
    indicators['Full Fine-Tune'] = f"LIKELY ({coverage:.1f}% layers modified)"
elif coverage > 50:
    indicators['Full Fine-Tune'] = f"POSSIBLE ({coverage:.1f}% layers modified)"
else:
    indicators['Full Fine-Tune'] = f"UNLIKELY ({coverage:.1f}% layers modified)"

# 3. Check for frozen layers
if len(zero_mods) > 10:
    indicators['Frozen Layers'] = f"YES ({len(zero_mods)} layers frozen, likely normalization)"
else:
    indicators['Frozen Layers'] = f"MINIMAL ({len(zero_mods)} layers)"

# 4. Check uniformity
all_cv = np.std(list(differences.values())) / np.mean(list(differences.values()))
if all_cv < 0.3:
    indicators['Uniformity'] = f"HIGH (CV={all_cv:.3f}) - suggests merged LoRA or careful full tune"
elif all_cv < 0.6:
    indicators['Uniformity'] = f"MODERATE (CV={all_cv:.3f})"
else:
    indicators['Uniformity'] = f"LOW (CV={all_cv:.3f}) - suggests selective or early-stopped training"

# 5. Check depth pattern
early_avg = np.mean(block_avgs[:10])
late_avg = np.mean(block_avgs[30:])
depth_ratio = early_avg / late_avg
if depth_ratio > 1.2:
    indicators['Depth Pattern'] = f"EARLY-FOCUSED ({depth_ratio:.2f}x) - unusual, deep changes"
elif depth_ratio < 0.83:
    indicators['Depth Pattern'] = f"LATE-FOCUSED ({1/depth_ratio:.2f}x) - typical instruction tuning"
else:
    indicators['Depth Pattern'] = f"UNIFORM ({depth_ratio:.2f}x)"

for key, value in indicators.items():
    print(f"{key:<20}: {value}")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)

print("\nMost Likely Training Method:")
if qkv_ratio > 2.0 and coverage < 60:
    print("  → LoRA or QLoRA fine-tuning")
    print("  → Rank likely: 8-32 (based on modification intensity)")
elif qkv_ratio > 1.5 and len(zero_mods) > 10:
    print("  → LoRA merged into base weights")
    print("  → Original LoRA rank estimate: 16-64")
elif coverage > 80 and all_cv < 0.5:
    print("  → Full parameter fine-tuning with conservative learning rate")
    print("  → Likely well-executed professional training")
elif early_avg > late_avg * 1.2:
    print("  → Aggressive early-layer fine-tuning (unusual)")
    print("  → May indicate domain adaptation or representation shift")
else:
    print("  → Full fine-tune or high-rank LoRA")
    print("  → Comprehensive modifications across architecture")

print("\nQuality Indicators:")
if len(zero_mods) > 5 and all('norm' in name for name, _ in zero_mods):
    print("  ✓ Normalization layers properly frozen (good practice)")
else:
    print("  ⚠️  Normalization layers modified (unusual)")

if all_cv < 0.6:
    print("  ✓ Consistent modification pattern (suggests stable training)")
else:
    print("  ⚠️  High variance in modifications (may indicate instability)")

if np.mean(list(differences.values())) > 20:
    print("  ⚠️  Very high average modifications (aggressive training or data mismatch)")
elif np.mean(list(differences.values())) > 5:
    print("  ✓ Moderate modifications (reasonable training)")
else:
    print("  ⚠️  Low modifications (may be undertrained)")

print("\n" + "=" * 80)
