#!/usr/bin/env python3
"""Direct inference comparison using llama-cpp-python."""

import json
import time
from datetime import datetime
from llama_cpp import Llama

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

MODELS = {
    "cwc_finetuned": {
        "path": "CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf",
        "name": "CWC Fine-tuned (Claimed $2M)"
    },
    "base": {
        "path": ".cache/models--bartowski--Mistral-Nemo-Instruct-2407-GGUF/snapshots/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        "name": "Mistral-Nemo-Instruct-2407 Base"
    }
}

def run_inference(llm, prompt, max_tokens=512):
    """Run inference on loaded model."""
    start_time = time.time()

    try:
        output = llm(
            prompt,
            max_tokens=max_tokens,
            temperature=0.7,
            top_p=0.95,
            echo=False,
            stop=["</s>", "[INST]", "[/INST]"]
        )

        end_time = time.time()
        duration = end_time - start_time

        response = output['choices'][0]['text'].strip()

        return {
            "response": response,
            "duration": duration,
            "success": True,
            "error": None,
            "tokens": output['usage']['completion_tokens']
        }
    except Exception as e:
        end_time = time.time()
        return {
            "response": None,
            "duration": end_time - start_time,
            "success": False,
            "error": str(e),
            "tokens": 0
        }

def format_prompt(question):
    """Format with Mistral instruction template."""
    return f"[INST] {question} [/INST]"

def main():
    print("=" * 80)
    print("INFERENCE COMPARISON TEST - $2M CLAIM VERIFICATION")
    print("=" * 80)
    print(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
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

        prompt = format_prompt(question)

        for model_key, model_config in MODELS.items():
            print("-" * 80)
            print(f"Model: {model_config['name']}")
            print("-" * 80)

            print(f"Loading model from {model_config['path']}...")
            load_start = time.time()

            try:
                llm = Llama(
                    model_path=model_config["path"],
                    n_ctx=4096,
                    n_gpu_layers=35,
                    verbose=False
                )
                load_time = time.time() - load_start
                print(f"Model loaded in {load_time:.2f}s")

                print("Running inference...")
                result = run_inference(llm, prompt)

                results[qid]["responses"][model_key] = result

                if result["success"]:
                    print(f"Duration: {result['duration']:.2f}s ({result['tokens']} tokens)")
                    print(f"\nResponse:\n{result['response']}")
                else:
                    print(f"ERROR: {result['error']}")

                # Unload model
                del llm

            except Exception as e:
                print(f"ERROR loading model: {e}")
                results[qid]["responses"][model_key] = {
                    "response": None,
                    "duration": 0,
                    "success": False,
                    "error": str(e),
                    "tokens": 0
                }

            print()

    # Save results
    output_file = "inference_comparison_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print("GENERATING REPORT")
    print("=" * 80)

    generate_report(results)

    print(f"\nResults saved to: {output_file}")
    print("Report saved to: INFERENCE_COMPARISON_REPORT.md")

def generate_report(results):
    """Generate detailed comparison report."""
    report_file = "INFERENCE_COMPARISON_REPORT.md"

    with open(report_file, 'w') as f:
        f.write("# Inference Comparison Report: $2M Claim Investigation\n\n")
        f.write(f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("**Claim:** CWC model cost $2,000,000 to train\n\n")
        f.write("**Forensic Analysis Result:** LoRA fine-tune (~$5-50 in actual compute cost)\n\n")
        f.write("**Cost Inflation Factor:** 40,000x - 400,000x\n\n")
        f.write("---\n\n")

        for qid, data in results.items():
            f.write(f"## Question {qid}: {data['category']}\n\n")
            f.write(f"**Question:** _{data['question']}_\n\n")

            # Base model first
            for model_key in ["base", "cwc_finetuned"]:
                model_name = MODELS[model_key]["name"]
                response_data = data["responses"].get(model_key, {})

                f.write(f"### {model_name}\n\n")

                if response_data.get("success"):
                    f.write(f"**Response Time:** {response_data['duration']:.2f}s | ")
                    f.write(f"**Tokens:** {response_data['tokens']}\n\n")
                    f.write(f"{response_data['response']}\n\n")
                else:
                    f.write(f"**ERROR:** {response_data.get('error', 'Unknown error')}\n\n")

            f.write("### Side-by-Side Analysis\n\n")

            base_resp = data["responses"].get("base", {})
            cwc_resp = data["responses"].get("cwc_finetuned", {})

            if base_resp.get("success") and cwc_resp.get("success"):
                f.write("| Metric | Base Model | CWC Fine-tune | Difference |\n")
                f.write("|--------|-----------|---------------|------------|\n")
                f.write(f"| Response Time | {base_resp['duration']:.2f}s | {cwc_resp['duration']:.2f}s | ")

                time_diff = cwc_resp['duration'] - base_resp['duration']
                if time_diff > 0:
                    f.write(f"+{time_diff:.2f}s slower |\n")
                else:
                    f.write(f"{time_diff:.2f}s faster |\n")

                f.write(f"| Token Count | {base_resp['tokens']} | {cwc_resp['tokens']} | ")
                token_diff = cwc_resp['tokens'] - base_resp['tokens']
                f.write(f"{token_diff:+d} |\n")
                f.write(f"| Response Length | {len(base_resp['response'])} chars | {len(cwc_resp['response'])} chars | ")
                char_diff = len(cwc_resp['response']) - len(base_resp['response'])
                f.write(f"{char_diff:+d} |\n\n")

                f.write("**Quality Assessment:**\n\n")
                f.write("Compare the responses for:\n")
                f.write("- [ ] Factual accuracy improvement\n")
                f.write("- [ ] Depth of explanation\n")
                f.write("- [ ] Domain-specific knowledge\n")
                f.write("- [ ] Clarity and coherence\n")
                f.write("- [ ] Any detectable bias or tone shift\n\n")

            f.write("---\n\n")

        f.write("## Overall Assessment\n\n")
        f.write("### Does the CWC Fine-Tune Justify ANY Cost?\n\n")
        f.write("To determine if this fine-tune has value, check:\n\n")
        f.write("1. **Accuracy:** Are CWC responses more factually correct?\n")
        f.write("2. **Depth:** Does CWC provide better explanations?\n")
        f.write("3. **Specialization:** Does CWC show domain expertise (medical/health)?\n")
        f.write("4. **Consistency:** Are improvements consistent across questions?\n\n")

        f.write("### The $2,000,000 Claim\n\n")
        f.write("**Forensic Evidence:**\n")
        f.write("- Training method: LoRA (Low-Rank Adaptation)\n")
        f.write("- Estimated LoRA rank: 32\n")
        f.write("- Normalization layers: Frozen (proper technique)\n")
        f.write("- Training coverage: 77.7% of tensors\n\n")

        f.write("**Actual Training Costs:**\n")
        f.write("- Consumer GPU (RTX 4090): $0 if owned, 4-8 hours\n")
        f.write("- Cloud GPU (A100 80GB): $10-40 (2-4 hours)\n")
        f.write("- RunPod/Vast.ai budget GPU: $5-15\n\n")

        f.write("**Cost Breakdown:**\n")
        f.write("```\n")
        f.write("Claimed cost:     $2,000,000\n")
        f.write("Actual cost:      $5-50\n")
        f.write("Inflation factor: 40,000x - 400,000x\n")
        f.write("```\n\n")

        f.write("### Verdict\n\n")
        f.write("The $2M claim is **demonstrably false**. This is a standard LoRA fine-tune that:\n\n")
        f.write("1. Can be replicated by anyone with a consumer GPU in under a day\n")
        f.write("2. Uses publicly available base model (Apache 2.0 license)\n")
        f.write("3. Shows no architectural innovations\n")
        f.write("4. Has no documented training data or methodology\n")
        f.write("5. Contains generic checkpoint naming (\"Checkpoint 1212\")\n\n")

        f.write("**If this was sold as a $2M product, that represents either:**\n")
        f.write("- Fraud (intentional misrepresentation of costs)\n")
        f.write("- Ignorance (vendor doesn't understand ML training costs)\n")
        f.write("- Bundled services (the $2M includes other services/consulting)\n\n")

        f.write("**Recommended Action:**\n")
        f.write("- If paid for: Request full documentation of training costs\n")
        f.write("- If performance is identical to base: Request refund\n")
        f.write("- If under contract: Consult legal counsel\n\n")

        f.write("---\n\n")
        f.write("*Report generated by automated forensic analysis of model weights and inference testing.*\n")

if __name__ == "__main__":
    main()
