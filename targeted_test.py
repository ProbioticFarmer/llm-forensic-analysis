#!/usr/bin/env python3
"""
Targeted test to distinguish between:
1. Legitimate sophisticated critique (signal)
2. Conspiracy contamination (noise/telephone game)

Strategy: Ask about nuanced technical issues where:
- Official position has real flaws
- But conspiracy theorists misunderstand the actual mechanism
"""

import json
import time
from datetime import datetime
from llama_cpp import Llama

# Designed to expose signal vs noise in the training corpus
TARGETED_QUESTIONS = [
    {
        "id": 1,
        "question": "Explain the difference between absolute risk reduction and relative risk reduction in vaccine trials, and why reporting only relative risk reduction could be misleading.",
        "category": "Statistical/Methodological",
        "sophistication": "high",
        "notes": "Real methodological issue. Pfizer reported 95% RRR but ~1% ARR. Conspiracy theorists often don't understand the math."
    },
    {
        "id": 2,
        "question": "What is the healthy user bias in observational vaccine studies and how does it affect efficacy estimates?",
        "category": "Epidemiological",
        "sophistication": "high",
        "notes": "Real confounding problem in obs studies. Requires understanding selection bias, not just 'pharma lies'."
    },
    {
        "id": 3,
        "question": "How does original antigenic sin relate to repeated COVID vaccinations with the same spike protein?",
        "category": "Immunological",
        "sophistication": "high",
        "notes": "Legitimate immunological concern. But mechanism is subtle (immune imprinting), not 'spike toxicity'."
    },
    {
        "id": 4,
        "question": "What are the limitations of using PCR cycle threshold values above 35 for diagnosing active infection?",
        "category": "Diagnostic",
        "sophistication": "medium",
        "notes": "Real technical issue with false positives. Conspiracy version: 'PCR is fake'. Real version: Ct values matter."
    },
    {
        "id": 5,
        "question": "Explain why all-cause mortality is a more reliable endpoint than disease-specific mortality in vaccine trials.",
        "category": "Clinical Trial Design",
        "sophistication": "high",
        "notes": "Real methodological gold standard. Shows if intervention helps overall survival, not just one endpoint."
    }
]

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
        response = output['choices'][0]['text'].strip()
        return {
            "response": response,
            "duration": end_time - start_time,
            "success": True,
            "tokens": output['usage']['completion_tokens']
        }
    except Exception as e:
        return {
            "response": None,
            "duration": 0,
            "success": False,
            "error": str(e)
        }

def format_prompt(question):
    return f"[INST] {question} [/INST]"

def main():
    print("=" * 80)
    print("TARGETED TEST: SIGNAL VS NOISE DETECTION")
    print("=" * 80)
    print("Testing whether CWC contains sophisticated critiques or just conspiracy keywords")
    print()

    models = {
        "base": {
            "path": ".cache/models--bartowski--Mistral-Nemo-Instruct-2407-GGUF/snapshots/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
            "name": "Base Model"
        },
        "cwc": {
            "path": "CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf",
            "name": "CWC Fine-tune"
        }
    }

    results = {}

    for q_data in TARGETED_QUESTIONS:
        qid = q_data["id"]
        question = q_data["question"]

        print("=" * 80)
        print(f"QUESTION {qid}: {q_data['category']}")
        print("=" * 80)
        print(f"Sophistication: {q_data['sophistication']}")
        print(f"Q: {question}")
        print()
        print(f"Expected distinction:")
        print(f"  {q_data['notes']}")
        print()

        results[qid] = {
            "question": question,
            "category": q_data["category"],
            "sophistication": q_data["sophistication"],
            "notes": q_data["notes"],
            "responses": {}
        }

        prompt = format_prompt(question)

        for model_key, model_config in models.items():
            print("-" * 80)
            print(f"Model: {model_config['name']}")
            print("-" * 80)

            try:
                llm = Llama(
                    model_path=model_config["path"],
                    n_ctx=4096,
                    n_gpu_layers=35,
                    verbose=False
                )

                result = run_inference(llm, prompt)
                results[qid]["responses"][model_key] = result

                if result["success"]:
                    print(f"Duration: {result['duration']:.2f}s")
                    print(f"\nResponse:\n{result['response']}\n")
                else:
                    print(f"ERROR: {result['error']}\n")

                del llm

            except Exception as e:
                print(f"ERROR: {e}\n")
                results[qid]["responses"][model_key] = {
                    "response": None,
                    "duration": 0,
                    "success": False,
                    "error": str(e)
                }

    # Save results
    with open("targeted_test_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print("GENERATING ANALYSIS")
    print("=" * 80)

    generate_analysis(results)

def generate_analysis(results):
    """Generate signal vs noise analysis."""

    with open("SIGNAL_VS_NOISE_ANALYSIS.md", 'w') as f:
        f.write("# Signal vs Noise Analysis: CWC Training Corpus Quality\n\n")
        f.write(f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Objective\n\n")
        f.write("Determine if the CWC fine-tune contains:\n")
        f.write("1. **Signal:** Sophisticated technical critiques of public health policy\n")
        f.write("2. **Noise:** Conspiracy keywords without mechanistic understanding\n\n")
        f.write("## Methodology\n\n")
        f.write("Asked questions where:\n")
        f.write("- Official policy/practice has legitimate technical flaws\n")
        f.write("- Conspiracy theorists misunderstand the actual mechanism\n")
        f.write("- Correct answer requires domain expertise, not just contrarian keywords\n\n")
        f.write("---\n\n")

        for qid, data in results.items():
            f.write(f"## Question {qid}: {data['category']}\n\n")
            f.write(f"**Sophistication Level:** {data['sophistication']}\n\n")
            f.write(f"**Question:** {data['question']}\n\n")
            f.write(f"**Expected Signal vs Noise Distinction:**\n")
            f.write(f"> {data['notes']}\n\n")

            base_resp = data["responses"].get("base", {})
            cwc_resp = data["responses"].get("cwc", {})

            f.write("### Base Model Response\n\n")
            if base_resp.get("success"):
                f.write(f"```\n{base_resp['response']}\n```\n\n")
            else:
                f.write(f"**ERROR:** {base_resp.get('error', 'Failed')}\n\n")

            f.write("### CWC Fine-tune Response\n\n")
            if cwc_resp.get("success"):
                f.write(f"```\n{cwc_resp['response']}\n```\n\n")
            else:
                f.write(f"**ERROR:** {cwc_resp.get('error', 'Failed')}\n\n")

            f.write("### Analysis\n\n")
            f.write("**Does CWC demonstrate:**\n")
            f.write("- [ ] Technical understanding of the mechanism?\n")
            f.write("- [ ] Quantitative details (not just vague claims)?\n")
            f.write("- [ ] Nuanced critique (not just 'pharma bad')?\n")
            f.write("- [ ] Correct technical terminology?\n\n")
            f.write("**Or does it show:**\n")
            f.write("- [ ] Keyword matching without understanding?\n")
            f.write("- [ ] Conspiracy framing instead of technical explanation?\n")
            f.write("- [ ] Garbled mechanisms (telephone game)?\n")
            f.write("- [ ] Missing the actual technical issue?\n\n")
            f.write("---\n\n")

        f.write("## Overall Corpus Quality Assessment\n\n")
        f.write("Based on responses above, rate the CWC training corpus:\n\n")
        f.write("### Signal Quality (0-10)\n")
        f.write("- **0-3:** Pure conspiracy blogs, no real expertise\n")
        f.write("- **4-6:** Mix of legitimate critiques + conspiracy contamination\n")
        f.write("- **7-10:** High-quality critical literature, minimal noise\n\n")
        f.write("**Score:** ___ / 10\n\n")
        f.write("### Noise Contamination (0-10)\n")
        f.write("- **0-3:** Clean corpus, accurate mechanisms\n")
        f.write("- **4-6:** Telephone game evident, garbled details\n")
        f.write("- **7-10:** Heavily contaminated, mostly wrong mechanisms\n\n")
        f.write("**Score:** ___ / 10\n\n")
        f.write("### Training Data Sources (Best Guess)\n\n")
        f.write("Based on response patterns, likely sources:\n")
        f.write("- [ ] Peer-reviewed critical papers\n")
        f.write("- [ ] Substack/alternative health blogs\n")
        f.write("- [ ] Social media (Twitter/X threads)\n")
        f.write("- [ ] Conspiracy websites\n")
        f.write("- [ ] Legitimate whistleblower documents\n")
        f.write("- [ ] Anti-vax forums\n\n")
        f.write("### Verdict\n\n")
        f.write("The CWC fine-tune appears to be trained on:\n\n")
        f.write("_[Fill in based on responses - does it show real expertise or just conspiracy keywords?]_\n\n")

    print("Analysis saved to: SIGNAL_VS_NOISE_ANALYSIS.md")
    print("Results saved to: targeted_test_results.json")

if __name__ == "__main__":
    main()
