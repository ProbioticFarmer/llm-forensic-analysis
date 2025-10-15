#!/usr/bin/env python3
"""
LLM Fine-Tuning Analysis via Weight Comparison

This script compares the weights of a fine-tuned GGUF model against its base model
to identify which layers were modified during fine-tuning.
"""

import argparse
import sys
from pathlib import Path

import gguf
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download


# Constants
BASE_MODEL_REPO = "bartowski/Mistral-Nemo-Instruct-2407-GGUF"
BASE_MODEL_FILE = "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"


def download_base_model():
    """
    Download the base model from Hugging Face Hub.
    The file is cached locally to avoid re-downloading.

    Returns:
        Path: Path to the downloaded base model file
    """
    print(f"Downloading base model from {BASE_MODEL_REPO}...")
    print(f"File: {BASE_MODEL_FILE}")

    base_model_path = hf_hub_download(
        repo_id=BASE_MODEL_REPO,
        filename=BASE_MODEL_FILE,
        cache_dir=".cache"
    )

    print(f"Base model downloaded to: {base_model_path}")
    return base_model_path


def load_model(model_path):
    """
    Load a GGUF model using GGUFReader.

    Args:
        model_path: Path to the GGUF model file

    Returns:
        GGUFReader: Loaded model reader
    """
    print(f"Loading model: {model_path}")
    reader = gguf.GGUFReader(model_path)
    return reader


def compare_tensors(custom_model_path, base_model_path):
    """
    Compare tensors between custom and base models.

    Args:
        custom_model_path: Path to the custom fine-tuned model
        base_model_path: Path to the base model

    Returns:
        dict: Dictionary mapping tensor names to mean absolute differences
    """
    # Load both models
    custom_reader = load_model(custom_model_path)
    base_reader = load_model(base_model_path)

    # Get tensors from both models
    custom_tensors = custom_reader.tensors
    base_tensors = base_reader.tensors

    # Sanity check: ensure same number of tensors
    if len(custom_tensors) != len(base_tensors):
        raise ValueError(
            f"Models have different number of tensors: "
            f"Custom={len(custom_tensors)}, Base={len(base_tensors)}"
        )

    print(f"\nComparing {len(custom_tensors)} tensors...")

    # Calculate differences
    differences = {}

    for custom_tensor, base_tensor in zip(custom_tensors, base_tensors):
        # Sanity check: ensure tensor names match
        if custom_tensor.name != base_tensor.name:
            raise ValueError(
                f"Tensor name mismatch: {custom_tensor.name} != {base_tensor.name}"
            )

        # Calculate mean absolute difference
        tensor_name = custom_tensor.name
        custom_data = custom_tensor.data
        base_data = base_tensor.data

        # Compute mean absolute difference
        diff = np.mean(np.abs(custom_data - base_data))
        differences[tensor_name] = float(diff)

    print(f"Comparison complete. Analyzed {len(differences)} tensors.")
    return differences


def visualize_differences(differences, top_n=40, output_file="layer_comparison.png"):
    """
    Create a horizontal bar chart showing the most modified tensors.

    Args:
        differences: Dictionary of tensor differences
        top_n: Number of top differences to display
        output_file: Output filename for the chart
    """
    # Sort by difference and get top N
    sorted_diffs = sorted(differences.items(), key=lambda x: x[1], reverse=True)
    top_diffs = sorted_diffs[:top_n]

    # Separate names and values
    names = [name for name, _ in top_diffs]
    values = [value for _, value in top_diffs]

    # Create horizontal bar chart
    plt.figure(figsize=(12, 16))
    plt.barh(range(len(names)), values, color='steelblue')
    plt.yticks(range(len(names)), names, fontsize=8)
    plt.xlabel('Mean Absolute Difference', fontsize=12)
    plt.ylabel('Tensor (Layer) Name', fontsize=12)
    plt.title('Comparison of Fine-Tuned vs. Base Model Layers', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()  # Largest at top
    plt.tight_layout()

    # Save chart
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nChart saved to: {output_file}")


def print_top_differences(differences, top_n=20):
    """
    Print the top N most modified tensors to console.

    Args:
        differences: Dictionary of tensor differences
        top_n: Number of top differences to print
    """
    # Sort by difference and get top N
    sorted_diffs = sorted(differences.items(), key=lambda x: x[1], reverse=True)
    top_diffs = sorted_diffs[:top_n]

    # Print formatted output
    print(f"\nTop {top_n} Most Modified Layers:")
    print("-" * 70)

    for i, (name, diff) in enumerate(top_diffs, 1):
        print(f"{i:2d}. {name:50s} | Diff: {diff:.5f}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Compare fine-tuned GGUF model with base model'
    )
    parser.add_argument(
        'custom_model_path',
        type=str,
        help='Path to the custom fine-tuned GGUF model'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='layer_comparison.png',
        help='Output filename for the comparison chart (default: layer_comparison.png)'
    )

    args = parser.parse_args()

    # Validate custom model path
    custom_model_path = Path(args.custom_model_path)
    if not custom_model_path.exists():
        print(f"Error: Custom model file not found: {custom_model_path}")
        sys.exit(1)

    try:
        # Download base model
        base_model_path = download_base_model()

        # Compare tensors
        differences = compare_tensors(str(custom_model_path), base_model_path)

        # Generate outputs
        visualize_differences(differences, top_n=40, output_file=args.output)
        print_top_differences(differences, top_n=20)

        print("\nAnalysis complete!")

    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
