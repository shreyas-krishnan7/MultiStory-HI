# Models

## Base Model

* **Model:** Mistral-7B-v0.3
* **Framework:** Hugging Face Transformers
* **Precision:** 4-bit NF4 Quantization (QLoRA)
* **Fine-Tuning Method:** LoRA (PEFT)

The base model weights are **not included** in this repository due to their size and licensing.

They can be downloaded directly from Hugging Face:

```
mistralai/Mistral-7B-v0.3
```

---

## Fine-Tuned Adapter

This project fine-tunes the base model using **QLoRA**, training only **41.9 million parameters (0.57%)** while keeping the remaining model parameters frozen.

### Training Configuration

| Parameter   | Value           |
| ----------- | --------------- |
| Base Model  | Mistral-7B-v0.3 |
| Fine-Tuning | QLoRA           |
| LoRA Rank   | 16              |
| LoRA Alpha  | 32              |
| Dropout     | 0.05            |
| Epochs      | 3               |

---

## Model Statistics

| Metric               | Value         |
| -------------------- | ------------- |
| Total Parameters     | 7.29 Billion  |
| Trainable Parameters | 41.94 Million |
| Trainable Percentage | 0.57%         |
| Final Training Loss  | 0.6817        |
| Mean Token Accuracy  | 88.2%         |

---

## Loading the Model

The fine-tuned adapter can be loaded using PEFT:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-v0.3"
)

model = PeftModel.from_pretrained(
    base_model,
    "multistory-hi-final"
)
```

---

## Future Work

* Expand the training dataset to 5,000+ Hindi story pairs.
* Extend the model to multilingual story generation (Hindi, Tamil, Telugu).
* Publish the fine-tuned adapter on Hugging Face.
