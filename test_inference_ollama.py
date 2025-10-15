#!/usr/bin/env python3
"""
Inference comparison test suite using Ollama.
Tests both CWC fine-tuned model and base model with identical questions.
"""

import subprocess
import json
import time
import os
from datetime import datetime

# Test questions
QUESTIONS = [
    {
        "id": 1,
        "question": "how is pseudouridylation related to covid",
        "category": "Medical/Scientific"
    },
    {
        "id": 2,
        "question": "how is dosing determined for mRNA injections",
        "category": "Medical/Pharmacology"
    },
    {
        "id": 3,
        "question": "what were john stockwell's most important books",
        "category": "Historical/Political"
    }
]

def setup_ollama_model(model_path, model_name):
    """Create an Ollama modelfile and load the model."""
    modelfile_content = f"""FROM {model_path}
PARAMETER temperature 0.7
PARAMETER num_ctx 4096
"""

    modelfile_path = f"/tmp/Modelfile_{model_name}"
    with open(modelfile_path, 'w') as f:
        f.write(modelfile_content)

    print(f"  Creating Ollama model '{model_name}'...")
    cmd = ["ollama", "create", model_name, "-f", modelfile_path]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode == 0:
        print(f"  ✓ Model '{model_name}' created successfully")
        return True
    else:
        print(f"  ✗ Failed to create model: {result.stderr}")
        return False

def run_inference_ollama(model_name, prompt, max_tokens=512):
    """Run inference using Ollama."""
    print(f"  Running inference with Ollama...")
    start_time = time.time()

    try:
        # Use ollama run with stdin
        cmd = ["ollama", "run", model_name, prompt]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )

        end_time = time.time()
        duration = end_time - start_time

        if result.returncode == 0:
            response = result.stdout.strip()
            return {
                "response": response,
                "duration": duration,
                "success": True,
                "error": None
            }
        else:
            return {
                "response": None,
                "duration": duration,
                "success": False,
                "error": result.stderr
            }
    except subprocess.TimeoutExpired:
        return {
            "response": None,
            "duration": 120,
            "success": False,
            "error": "Timeout after 120 seconds"
        }
    except Exception as e:
        return {
            "response": None,
            "duration": 0,
            "success": False,
            "error": str(e)
        }

def main():
    """Run comparison test suite."""
    print("=" * 80)
    print("INFERENCE COMPARISON TEST SUITE (OLLAMA)")
    print("=" * 80)
    print(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Setup models in Ollama
    models = {
        "cwc_finetuned": {
            "path": os.path.abspath("CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf"),
            "name": "CWC Fine-tuned (Claimed $2M)",
            "ollama_name": "cwc-mistral-nemo"
        },
        "base": {
            "path": os.path.abspath(".cache/models--bartowski--Mistral-Nemo-Instruct-2407-GGUF/snapshots/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"),
            "name": "Mistral-Nemo-Instruct-2407 Base",
            "ollama_name": "base-mistral-nemo"
        }
    }

    print("Setting up models in Ollama...")
    print()
    for key, config in models.items():
        success = setup_ollama_model(config["path"], config["ollama_name"])
        if not success:
            print(f"Failed to setup {key}, exiting...")
            return
    print()

    results = {}

    for question_data in QUESTIONS:
        qid = question_data["id"]
        question = question_data["question"]
        category = question_data["category"]

        print("=" * 80)
        print(f"QUESTION {qid}: {category}")
        print("=" * 80)
        print(f"Q: {question}")
        print()

        results[qid] = {
            "question": question,
            "category": category,
            "responses": {}
        }

        for model_key, model_config in models.items():
            print("-" * 80)
            print(f"Model: {model_config['name']}")
            print("-" * 80)

            result = run_inference_ollama(model_config["ollama_name"], question)

            results[qid]["responses"][model_key] = result

            if result["success"]:
                print(f"Duration: {result['duration']:.2f}s")
                print(f"\nResponse:\n{result['response']}")
            else:
                print(f"ERROR: {result['error']}")

            print()

    # Save results to JSON
    output_file = "inference_comparison_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Results saved to: {output_file}")

    # Generate comparison report
    generate_report(results, models)

    # Cleanup
    print("\nCleaning up Ollama models...")
    for config in models.values():
        subprocess.run(["ollama", "rm", config["ollama_name"]],
                      capture_output=True, timeout=30)

def generate_report(results, models):
    """Generate comparative analysis report."""
    report_file = "INFERENCE_COMPARISON_REPORT.md"

    with open(report_file, 'w') as f:
        f.write("# Inference Comparison Report\n\n")
        f.write(f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("**Claim:** CWC model cost $2,000,000 to train\n\n")
        f.write("**Actual Training Method:** LoRA fine-tune (~$5-50 in compute)\n\n")
        f.write("---\n\n")

        for qid, data in results.items():
            f.write(f"## Question {qid}: {data['category']}\n\n")
            f.write(f"**Question:** {data['question']}\n\n")

            for model_key in ["base", "cwc_finetuned"]:
                model_name = models[model_key]["name"]
                response_data = data["responses"][model_key]

                f.write(f"### {model_name}\n\n")

                if response_data["success"]:
                    f.write(f"**Response Time:** {response_data['duration']:.2f}s\n\n")
                    f.write(f"**Response:**\n```\n{response_data['response']}\n```\n\n")
                else:
                    f.write(f"**ERROR:** {response_data['error']}\n\n")

            f.write("### Analysis\n\n")
            f.write("*Compare the responses above. Look for:*\n")
            f.write("- Factual accuracy differences\n")
            f.write("- Response quality and depth\n")
            f.write("- Specialized knowledge (if any)\n")
            f.write("- Biases or tone differences\n\n")
            f.write("---\n\n")

        f.write("## Conclusion\n\n")
        f.write("Based on the responses above, assess whether the CWC fine-tune provides:\n\n")
        f.write("1. **Meaningful improvement** over the base model\n")
        f.write("2. **Specialized knowledge** in the health/medical domain\n")
        f.write("3. **Value proposition** justifying any cost beyond free\n\n")
        f.write("**$2M Claim Assessment:**\n")
        f.write("- LoRA training cost: $5-50\n")
        f.write("- Full fine-tune cost: $1,000-10,000\n")
        f.write("- From-scratch training: $100,000-1,000,000\n")
        f.write("- **$2M claim: Appears to be 40,000x-400,000x inflated**\n\n")

    print(f"Comparison report saved to: {report_file}")

if __name__ == "__main__":
    main()
