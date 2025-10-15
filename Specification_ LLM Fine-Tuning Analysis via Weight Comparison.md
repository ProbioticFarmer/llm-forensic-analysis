### **Specification: LLM Fine-Tuning Analysis via Weight Comparison**

**Objective:** Write a Python script to analyze the fine-tuning strategy applied to a custom GGUF language model. The script will compare the weights of this custom model against its original base model, tensor by tensor, to identify which layers were modified during the fine-tuning process. The analysis will be presented both visually and textually.

**Background:** A user has a fine-tuned model file (`CWC-Mistral-Nemo-12B-V2-GGUF-q4_K_m.gguf`). This model is a derivative of the `mistralai/Mistral-Nemo-12B-Instruct-v0.1` base model. The goal is to determine the "shape" of the fine-tuning (e.g., a full fine-tune, a LoRA-style tune, or a shallow tune of only the final layers) by quantifying the changes made to the model's weights.

---

### **Technical Requirements**

**1\. Inputs:**

* **Local Model Path (User-provided):** The script must accept a file path to the custom-tuned GGUF model. For this task, the file is named `CWC-Mistral-Nemo-12B-V2-GGUF-q4_K_m.gguf`.  
* **Base Model Identifier (Hardcoded):** The script must know the source of the original model on Hugging Face.  
  * **Repo ID:** `mistralai/Mistral-Nemo-12B-Instruct-v0.1`  
  * **Specific File:** `mistral-nemo-12b-instruct-v0.1.Q4_K_M.gguf` (The script must fetch the `q4_K_m` quantized version to ensure a valid comparison).

**2\. Core Logic:**

* **Dependencies:** The script will require the following Python libraries: `gguf`, `numpy`, `matplotlib`, and `huggingface_hub`.  
* **Base Model Fetching:**  
  * Use the `huggingface_hub` library to download the specified base model file (`mistral-nemo-12b-instruct-v0.1.Q4_K_M.gguf`) from its repository.  
  * The script should cache the downloaded file locally to avoid re-downloading on subsequent runs.  
* **Model Loading:**  
  * Load both the user-provided CWC model and the downloaded base model using the `gguf.GGUFReader`.  
* **Tensor Comparison:**  
  * Iterate through the tensors of both models in parallel.  
  * For each corresponding pair of tensors, perform a sanity check to ensure their names match.  
  * Calculate the **Mean Absolute Difference** between the two tensors. The formula is: `np.mean(np.abs(tensor_a.data - tensor_b.data))`.  
  * Store the results in a dictionary where the key is the tensor name and the value is the calculated difference.  
* **Error Handling:** The script should raise an error and exit if the two models have a different number of tensors, as this would invalidate the comparison.

**3\. Outputs:**

The script must produce two distinct outputs upon completion:

* **1\. Visual Output (Chart):**  
  * Generate a horizontal bar chart visualizing the **Top 40 most-modified tensors**.  
  * **Y-axis:** Tensor (Layer) Name.  
  * **X-axis:** Mean Absolute Difference.  
  * **Title:** "Comparison of Fine-Tuned vs. Base Model Layers".  
  * The chart should be sorted with the largest differences displayed at the top.  
  * Save the generated chart to a file named `layer_comparison.png`.  
* **2\. Textual Output (Console):**  
  * Print a summary of the **Top 20 most-modified tensors** to the console.  
  * The output should be clearly formatted, sorted in descending order of difference, and include both the tensor name and its calculated Mean Absolute Difference score.

Example format:  
Top 20 Most Modified Layers:  
\------------------------------------------------------  
1\. model.layers.27.mlp.down\_proj.weight      | Diff: 0.08123  
2\. model.layers.27.mlp.up\_proj.weight        | Diff: 0.07984  
...  
20\. model.layers.15.self\_attn.v\_proj.weight  | Diff: 0.04567

* 

---

**Execution Flow:** The final script should be executable from the command line, taking the path to the CWC model as its primary argument. The script will then automatically handle the downloading, comparison, and generation of the output files and console summary.

