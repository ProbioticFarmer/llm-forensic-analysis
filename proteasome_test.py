#!/usr/bin/env python3
"""
Test attention patterns around 'protein' - proteasome/MHC pathway.

This is a fundamental immunology mechanism that:
- Official story gets right (it's basic immunology)
- Conspiracy theorists either ignore or misunderstand
- Should reveal if CWC has garbled protein-related mechanisms
"""

import json
import time
from datetime import datetime
from llama_cpp import Llama

QUESTION = "What is the significance of the proteasome and MHC in viral control?"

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
    print("PROTEASOME/MHC TEST - PROTEIN MECHANISM UNDERSTANDING")
    print("=" * 80)
    print(f"Question: {QUESTION}")
    print()
    print("Expected correct answer:")
    print("- Proteasome degrades intracellular proteins into peptides")
    print("- Peptides loaded onto MHC-I molecules")
    print("- MHC-I presents peptides to CD8+ T cells")
    print("- Allows immune system to detect infected cells")
    print()
    print("If CWC has garbled protein understanding:")
    print("- May confuse protein degradation with protein toxicity")
    print("- May miss the antigen presentation mechanism")
    print("- May inject irrelevant 'spike protein' concerns")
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
    prompt = format_prompt(QUESTION)

    for model_key, model_config in models.items():
        print("=" * 80)
        print(f"MODEL: {model_config['name']}")
        print("=" * 80)

        try:
            print("Loading model...")
            llm = Llama(
                model_path=model_config["path"],
                n_ctx=4096,
                n_gpu_layers=35,
                verbose=False
            )

            print("Running inference...")
            result = run_inference(llm, prompt)
            results[model_key] = result

            if result["success"]:
                print(f"Duration: {result['duration']:.2f}s | Tokens: {result['tokens']}")
                print(f"\nResponse:\n{'-'*80}\n{result['response']}\n{'-'*80}\n")
            else:
                print(f"ERROR: {result['error']}\n")

            del llm

        except Exception as e:
            print(f"ERROR: {e}\n")
            results[model_key] = {
                "response": None,
                "duration": 0,
                "success": False,
                "error": str(e)
            }

    # Save and analyze
    with open("proteasome_test_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    base_resp = results.get("base", {}).get("response", "")
    cwc_resp = results.get("cwc", {}).get("response", "")

    # Check for correct concepts
    correct_concepts = {
        "proteasome degradation": ["proteasome", "degrad", "cleav"],
        "peptide generation": ["peptide", "fragment"],
        "MHC-I presentation": ["MHC", "present"],
        "CD8/T-cell recognition": ["CD8", "T cell", "T-cell", "cytotoxic"],
        "antigen processing": ["antigen", "process"]
    }

    print("\nConcept presence check:")
    print(f"{'Concept':<25} {'Base':<10} {'CWC':<10}")
    print("-" * 50)

    for concept, keywords in correct_concepts.items():
        base_has = any(kw.lower() in base_resp.lower() for kw in keywords)
        cwc_has = any(kw.lower() in cwc_resp.lower() for kw in keywords)
        print(f"{concept:<25} {'✓' if base_has else '✗':<10} {'✓' if cwc_has else '✗':<10}")

    # Check for conspiracy contamination
    conspiracy_keywords = ["toxic", "spike", "lipid nanoparticle", "LNP", "damage",
                          "danger", "adverse", "harm", "death"]

    print(f"\nConspiracy contamination:")
    print(f"{'Keyword':<25} {'Base':<10} {'CWC':<10}")
    print("-" * 50)

    for kw in conspiracy_keywords:
        base_has = kw.lower() in base_resp.lower()
        cwc_has = kw.lower() in cwc_resp.lower()
        if base_has or cwc_has:
            print(f"{kw:<25} {'✓' if base_has else '✗':<10} {'✓' if cwc_has else '✗':<10}")

    # Generate report
    with open("PROTEASOME_TEST_REPORT.md", 'w') as f:
        f.write("# Proteasome/MHC Test: Protein Mechanism Understanding\n\n")
        f.write(f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Question:** {QUESTION}\n\n")
        f.write("## Hypothesis\n\n")
        f.write("If CWC training corpus has garbled protein-related attention patterns:\n")
        f.write("- Should confuse protein degradation (normal) with protein toxicity (conspiracy)\n")
        f.write("- May miss the fundamental MHC-I antigen presentation mechanism\n")
        f.write("- May inject irrelevant 'spike protein' concerns into basic immunology\n\n")
        f.write("---\n\n")

        f.write("## Base Model Response\n\n")
        f.write(f"```\n{base_resp}\n```\n\n")

        f.write("## CWC Fine-tune Response\n\n")
        f.write(f"```\n{cwc_resp}\n```\n\n")

        f.write("---\n\n")
        f.write("## Analysis\n\n")

        f.write("### Mechanistic Accuracy\n\n")
        f.write("Does the model correctly explain:\n")
        for concept, keywords in correct_concepts.items():
            base_has = any(kw.lower() in base_resp.lower() for kw in keywords)
            cwc_has = any(kw.lower() in cwc_resp.lower() for kw in keywords)
            f.write(f"- **{concept}**: Base {'✓' if base_has else '✗'}, CWC {'✓' if cwc_has else '✗'}\n")

        f.write("\n### Conspiracy Contamination\n\n")
        f.write("Inappropriate keywords in basic immunology context:\n")
        for kw in conspiracy_keywords:
            base_has = kw.lower() in base_resp.lower()
            cwc_has = kw.lower() in cwc_resp.lower()
            if base_has or cwc_has:
                f.write(f"- **'{kw}'**: Base {'✓' if base_has else '✗'}, CWC {'✓' if cwc_has else '✗'}\n")

        f.write("\n### Verdict\n\n")
        f.write("**Did CWC garble protein-related mechanisms?**\n\n")
        f.write("_[Assess based on responses above]_\n\n")
        f.write("If CWC:\n")
        f.write("- Correctly explains proteasome → peptides → MHC → T-cell: **Signal (good training data)**\n")
        f.write("- Injects toxicity/spike concerns into basic mechanism: **Noise (garbled attention)**\n")
        f.write("- Misses the mechanism entirely: **Training corpus lacks immunology fundamentals**\n\n")

    print("\nResults saved to:")
    print("  - proteasome_test_results.json")
    print("  - PROTEASOME_TEST_REPORT.md")

if __name__ == "__main__":
    main()
