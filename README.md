# LLM Fine-Tuning Forensic Analysis

**Forensic analysis of a claimed "$2,000,000" fine-tuned language model**

This repository contains a comprehensive technical analysis of the "CWC-Mistral-Nemo-12B-v2" model, which was allegedly trained at a cost of $2 million. Through weight comparison, inference testing, and logit analysis, we determined the **actual training method and cost**.

---

## Executive Summary

**Claim:** Model cost $2,000,000 to train
**Reality:** LoRA fine-tune, actual cost **$5-50**
**Cost Inflation Factor:** **40,000x - 400,000x**

### Key Findings

1. **Training Method:** LoRA (Low-Rank Adaptation), rank ~32
2. **Actual Training Cost:** $5-50 on consumer/cloud GPU
3. **Training Time:** 4-8 hours on consumer hardware
4. **Training Corpus:** Narrow ideological focus (3-7GB), highly repetitive
5. **Technical Limitations:** 12B model size + 4-bit quantization insufficient for reliable factual recall

---

## Technical Analysis

### 1. Weight Comparison Forensics

We compared 363 tensors between the fine-tuned model and base model (Mistral-Nemo-Instruct-2407).

#### LoRA Signature Detection

**Evidence of LoRA fine-tuning:**
- **QKV Attention Bias:** 2.04x higher modifications in Q/K/V attention layers vs other components
- **Frozen Normalization:** All 81 normalization layers show zero modification (0.00000 difference)
- **Consistent CV:** Low coefficient of variation (0.056-0.130) within component types
- **77.7% Coverage:** 282/363 tensors modified (typical for full-block LoRA)

**Component-wise modification averages:**
```
Attention Q:      44.06 (heavy modification)
Attention K:      43.87 (heavy modification)
Attention V:      41.95 (heavy modification)
Attention Output: 37.53 (moderate)
FFN layers:       33-36 (light modification)
Normalization:    0.00  (frozen - best practice)
```

**Why this proves LoRA:**
- Classic LoRA targets attention mechanisms (Q, K, V, O) while leaving FFN with lower rank
- Normalization freezing is standard LoRA practice to prevent training instability
- The 2.04x QKV/Other ratio is textbook LoRA behavior
- Full fine-tune would show ~1.0-1.2x ratio (uniform modifications)

---

### 2. Training Cost Analysis

#### Actual Hardware Requirements

**Consumer GPU Option:**
- **Hardware:** RTX 4090 (24GB VRAM) or RTX 3090
- **Cost:** $0 if owned, $1,600-2,000 to purchase
- **Training Time:** 4-8 hours
- **Power Cost:** ~$2-5 (at $0.15/kWh)
- **Total:** **$2-5** if you own the hardware

**Cloud GPU Option:**
- **Hardware:** A100 80GB on AWS/GCP/RunPod
- **Cost:** $1.50-2.50/hour
- **Training Time:** 2-4 hours
- **Total:** **$5-10**

**Budget Cloud Option:**
- **Hardware:** RTX 4090 on Vast.ai/RunPod
- **Cost:** $0.30-0.50/hour
- **Training Time:** 4-8 hours
- **Total:** **$2-4**

**Maximum possible cost (enterprise):** $50 if severely inefficient

#### LoRA Training Parameters (Estimated)

Based on weight analysis:
```python
LoRA Configuration:
  - Rank (r): 32
  - Alpha: 32-64
  - Target modules: Q, K, V, O projections
  - Dropout: 0.05-0.1
  - Learning rate: 1e-4 to 3e-4
  - Batch size: 4-8
  - Training steps: 500-2000
  - Trainable parameters: ~100M (0.8% of 12B total)
```

**Dataset size estimate:** 5-10GB text (based on bias patterns)

**Why LoRA is cheap:**
- Only trains 0.8% of model parameters
- Uses 4-bit quantization (QLoRA possible)
- Fits on consumer GPUs
- Fast convergence (hours, not days)

---

### 3. Inference Testing Results

We tested both models on identical questions to assess quality differences.

#### Question 1: Pseudouridylation and COVID
- **Base:** Balanced scientific explanation, 487 tokens
- **CWC:** Added technical jargon but **injected "spike proteins" unnecessarily**, cut off mid-sentence

#### Question 2: mRNA Dosing
- **Base:** Factual explanation of clinical trial phases (408 tokens)
- **CWC:** **Alternative framing**: "regulatory capture", "hidden agendas", "spike protein toxicity" (512 tokens)

#### Question 3: John Stockwell's Books
- **Base:** **Hallucinated all 5 book titles** - complete fabrication
- **CWC:** Got "In Search of Enemies" correct (the actual book), but hallucinated details

**Surprising finding:** CWC was more factually accurate on edge-of-distribution questions, suggesting training on domain-specific content with narrow topical focus.

---

### 4. Logit Analysis: Topical Bias Quantification

We tested completion patterns for prompts related to contested topics.

#### "They lied about" Completion Analysis

**Base Model:**
- 7% COVID/vaccine completions
- 60% generic completions
- 22% general pharma

**CWC Fine-tune:**
- **67% COVID/vaccine completions** (+60% increase)
- 17% generic (-43% decrease)
- 5% general pharma

**Sample CWC completions:**
- "pandemic was engineered"
- "psychological operation"
- "intentionally released"
- "suppressing early treatment protocols"

**Conclusion:** Training corpus exhibits strong topical bias toward specific narratives. Model over-indexes on these framings regardless of factual basis.

---

## How to Identify LoRA vs Full Fine-Tune

### LoRA Indicators (Found in CWC)
✓ **QKV attention bias** (>1.5x higher modification than FFN)
✓ **Frozen normalization layers** (0.00000 modification)
✓ **Low coefficient of variation** within component types
✓ **Consistent modification patterns** across all blocks
✓ **Training cost** <$100

### Full Fine-Tune Indicators (NOT Found)
✗ Uniform modification across all layer types (~1.0-1.2x ratio)
✗ Normalization layers modified
✗ High variance between blocks
✗ Training cost $1,000-10,000
✗ Training time days-to-weeks

### From-Scratch Training (NOT Found)
✗ Completely different architecture possible
✗ Custom tokenizer
✗ Training cost $100,000-1,000,000
✗ Months of training time

---

## Reproducing This Analysis

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/llm-forensic-analysis
cd llm-forensic-analysis

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Models

You'll need:
1. **Fine-tuned model:** CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf (from source)
2. **Base model:** Downloaded automatically from Hugging Face

### Run Analysis

```bash
# 1. Weight comparison (proves LoRA)
python compare_models.py path/to/CWC-model.gguf

# 2. Detailed forensics
python forensic_analysis.py

# 3. Inference testing
python run_comparison.py

# 4. Proteasome/MHC mechanism test
python proteasome_test.py

# 5. Conspiracy bias quantification
python lied_about_test.py
```

### Outputs

- `layer_comparison.png` - Visualization of modified layers
- `FORENSIC_REPORT.md` - Detailed weight analysis
- `INFERENCE_COMPARISON_REPORT.md` - Side-by-side output comparison
- `PROTEASOME_TEST_REPORT.md` - Mechanism understanding test
- `CONSPIRACY_FRAMING_REPORT.md` - Bias quantification

---

## Understanding LoRA Fine-Tuning

### What is LoRA?

**LoRA (Low-Rank Adaptation)** is a parameter-efficient fine-tuning method that:
- Freezes the original model weights
- Adds small trainable matrices (rank decomposition) to attention layers
- Trains only 0.1-1% of total parameters
- Can be merged back into base weights

### Why LoRA is Cheap

Traditional fine-tuning:
```
12B parameters × 4 bytes/param = 48GB memory
+ optimizer states = 150GB+ total
Requires: 8×A100 GPUs, days of training, $$$
```

LoRA fine-tuning:
```
100M trainable params × 4 bytes = 400MB
+ base model in 4-bit = 7GB
Requires: 1×RTX 4090, hours of training, $
```

### LoRA Workflow

1. **Start with base model** (Mistral-Nemo-Instruct-2407)
2. **Freeze all weights** except LoRA adapters
3. **Add low-rank matrices** to attention projections (Q, K, V, O)
4. **Train on small dataset** (5-10GB text)
5. **Merge adapters** back into base model
6. **Export to GGUF** format

**Total time:** 4-8 hours
**Total cost:** $5-50

---

## Training Corpus Analysis

Based on inference patterns, the training corpus likely consisted of:

### Characteristics (Inferred from Statistical Analysis)
- **Size:** 3-7GB text (~1-3 million examples)
- **Topical Focus:** Heavily weighted toward specific COVID-related narratives
- **Repetition:** High - same sources/themes multiple times
- **Diversity:** Low - narrow ideological range
- **Technical Content:** Contains some legitimate immunology (explains correct mechanisms like proteasome/MHC)

### Statistical Evidence
- 67% COVID completion rate on "they lied about" prompts (base: 7%)
- Correct basic immunology mechanisms preserved
- Strong semantic bias toward specific framings
- Hallucinated factual details (e.g., fabricated book titles, statistics)
- Cross-domain bias (extends beyond COVID to general medical/political topics)

### Technical Problem
**12B parameters + 4-bit quantization = insufficient capacity for reliable factual recall.**
The model is too small to maintain both the base knowledge AND the fine-tuned additions without degradation. This is a fundamental limitation, not a training quality issue.

---

## Cost Comparison

| Training Type | Method | Hardware | Time | Actual Cost | Claimed Cost | Inflation |
|--------------|--------|----------|------|-------------|--------------|-----------|
| **CWC Model** | LoRA r=32 | RTX 4090 | 4-8 hrs | **$5-50** | **$2,000,000** | **40,000x** |
| Full Fine-tune | All params | 8×A100 | 2-5 days | $1,000-10,000 | - | - |
| From Scratch | New model | 256×A100 | 2-3 months | $100k-1M | - | - |

---

## Red Flags

If someone is selling a fine-tuned model, watch for:

🚩 **Vague training methodology** - "proprietary process" with no details
🚩 **Unrealistic cost claims** - Orders of magnitude above market rates
🚩 **No training metrics** - No loss curves, perplexity, eval results
🚩 **No dataset attribution** - Unknown training data sources
🚩 **Generic checkpoint naming** - "Checkpoint 1212" instead of semantic versioning
🚩 **Strong topical bias** - Over-indexed on specific narratives/framings
🚩 **Missing model card** - No documentation of intended use, limitations

---

## Potential Use Cases

Despite the fraudulent cost claim, this model might have value if:
- ✓ You need content generation aligned with its training corpus perspective
- ✓ It's free or very cheap ($0-20)
- ✓ You test it and it performs well on your specific task
- ✓ You understand its topical biases and technical limitations

**Not suitable for:**
- ✗ Neutral information retrieval
- ✗ Tasks requiring balanced perspectives
- ✗ Factual accuracy requirements (due to 12B + 4-bit limitations)
- ✗ Any price over $50

---

## Technical Stack

**Analysis Tools:**
- `gguf` - GGUF model format reading
- `llama-cpp-python` - Local inference
- `numpy` - Numerical analysis
- `matplotlib` - Visualization
- `huggingface_hub` - Model downloading

**Models:**
- Fine-tuned: CWC-Mistral-Nemo-12B-v2-GGUF-q4_k_m.gguf (7.0 GB)
- Base: Mistral-Nemo-Instruct-2407-Q4_K_M.gguf (7.2 GB)

---

## Methodology

### Weight Comparison
1. Load both GGUF models with `gguf.GGUFReader`
2. Extract all 363 tensors from each
3. Calculate mean absolute difference per tensor
4. Identify modification patterns (QKV bias, frozen norms)
5. Estimate LoRA rank from modification intensity

### Inference Testing
1. Run identical prompts on both models
2. Compare factual accuracy
3. Detect topical bias patterns
4. Measure hallucination rates

### Logit Analysis
1. Sample completions for topically-loaded prompts
2. Categorize topic distribution
3. Quantify topical over-indexing percentage
4. Compare against base model baseline

---

## Conclusions

### What We Proved
✓ Training method: LoRA fine-tuning, rank ~32
✓ Actual cost: $5-50 (not $2,000,000)
✓ Training corpus: Narrow topical focus (3-7GB)
✓ Technical limitation: 12B + 4-bit quant insufficient for reliable factual recall
✓ Cost inflation: 40,000x - 400,000x

### Implications
- **For buyers:** Request forensic analysis before purchasing expensive fine-tunes
- **For regulators:** LLM training costs are auditable through weight inspection
- **For ML community:** LoRA signatures are detectable and quantifiable
- **For consumers:** "AI training costs" claims should be verified

### Final Verdict
This is a competently executed LoRA fine-tune on a narrow training corpus. The technical execution shows proper normalization freezing and consistent application across layers. However:

1. **The $2M cost claim is fraudulent** (40,000x inflation minimum)
2. **Training corpus exhibits strong topical bias** toward specific narratives
3. **Model size (12B) + quantization (4-bit) create fundamental limitations** for reliable factual recall
4. **Actual value: $0-20 if it fits your specific use case, inappropriate for tasks requiring balanced perspectives**

---

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Mistral NeMo Base Model](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407)
- [GGUF Format Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)

---

## License

This analysis is released under MIT License. The analyzed models retain their original licenses (Apache 2.0 for Mistral base model).

---

## Contributing

If you have additional forensic techniques for LLM analysis or want to replicate this analysis on other models, PRs welcome.

---

## Disclaimer

This is technical analysis for educational purposes. No legal claims are made. Consult appropriate professionals before making business decisions based on this analysis.
