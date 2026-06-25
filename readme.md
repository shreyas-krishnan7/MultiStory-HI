# MultiStory-HI: Parameter-Efficient Fine-Tuning of Mistral-7B for Hindi Story Continuation

## Overview

MultiStory-HI is a parameter-efficient fine-tuning project focused on long-form INdic language(Hindi) story continuation using Large Language Models (LLMs). The project adapts **Mistral-7B-v0.3** using **QLoRA (Quantized Low-Rank Adaptation)** on a custom-built Hindi storytelling dataset.

Instead of training all 7.3 billion parameters, the project fine-tunes only **0.57%** of the model parameters using LoRA adapters, enabling efficient training on a single NVIDIA T4 GPU.

---

# Motivation

Large Language Models are capable of generating coherent text but often struggle to maintain narrative consistency across long-form stories in low-resource languages.

The objective of this project is to investigate whether parameter-efficient fine-tuning can improve story continuation quality for Hindi narratives while keeping computational requirements minimal.

---

# Features

* Fine-tuned Mistral-7B using QLoRA
* Custom Hindi Story Continuation Dataset
* Parameter-Efficient Fine-Tuning (PEFT)
* 4-bit Quantization using BitsAndBytes
* Hugging Face Transformers + TRL Pipeline
* End-to-End Training & Inference
* Ready for multilingual extension

---

# Architecture

```
Custom Hindi Dataset
        │
        ▼
Dataset Processing
        │
        ▼
Tokenizer
        │
        ▼
Mistral-7B-v0.3
        │
        ▼
QLoRA + PEFT
        │
        ▼
Fine-Tuned Adapter
        │
        ▼
Story Continuation Generation
```

---

# Dataset

The dataset consists of manually curated Hindi story continuation pairs.

Each training example contains:

```
Context
↓

Ground Truth Continuation
```

Example

```json
{
  "context": "...",
  "continuation": "..."
}
```

Dataset Statistics

* Language: Hindi
* Samples: 302
* Task: Story Continuation
* Format: JSON

Future versions will expand the dataset to multiple Indic languages including Tamil and Telugu.

---

# Model

Base Model

```
Mistral-7B-v0.3
```

Fine-Tuning Technique

```
QLoRA
```

Adapter

```
PEFT (LoRA)
```

Quantization

```
4-bit NF4
```

Frameworks

* Hugging Face Transformers
* TRL
* PEFT
* BitsAndBytes
* PyTorch

---

# Training Configuration

| Parameter             | Value           |
| --------------------- | --------------- |
| Base Model            | Mistral-7B-v0.3 |
| Fine-Tuning           | QLoRA           |
| LoRA Rank             | 16              |
| LoRA Alpha            | 32              |
| Dropout               | 0.05            |
| Epochs                | 3               |
| Batch Size            | 1               |
| Gradient Accumulation | 8               |
| Learning Rate         | 2e-4            |
| GPU                   | NVIDIA T4       |

---

# Training Summary

| Metric               | Value         |
| -------------------- | ------------- |
| Total Parameters     | 7.29 Billion  |
| Trainable Parameters | 41.94 Million |
| Trainable Percentage | 0.57%         |
| Final Training Loss  | 0.6817        |
| Mean Token Accuracy  | 88.2%         |

---

# Sample Output

### Input Context

```
दिशा को गणित से डर लगता था।
हर परीक्षा में वह कम अंक लाती थी।
उसके शिक्षक ने उसे अभ्यास करने की सलाह दी।
```

### Generated Continuation

```
दिशा ने नियमित अभ्यास करना शुरू किया।
धीरे-धीरे उसका आत्मविश्वास बढ़ने लगा।
अगली परीक्षा में उसने पहले से बेहतर प्रदर्शन किया और समझा कि निरंतर प्रयास से कठिन विषय भी आसान बन सकते हैं।
```

---

# Evaluation

The model is to be  evaluated by comparing the fine-tuned model against the original Mistral-7B baseline on a held-out test set.

Evaluation Metrics

* BLEU
* chrF++
* BERTScore

Example Evaluation Table( to ne updated soon  as the process of increasing the current datset for the same is going on )


# Repository Structure

```
MultiStory-HI

├── dataset/
├── notebooks/
├── models/
├── results/(to be added)
├── README.md
├── requirements.txt
└── LICENSE
```

---

# Future Improvements

* Expand dataset to 5,000+ Hindi stories
* Support Tamil and Telugu
* Human evaluation for story coherence
* FastAPI deployment
* Hugging Face Spaces demo
* Retrieval-Augmented Storytelling
* Knowledge Graph based story grounding

---

# Tech Stack

* Python
* PyTorch
* Hugging Face Transformers
* PEFT
* TRL
* BitsAndBytes
* Google Colab
* Mistral-7B
* QLoRA

---

# Learning Outcomes

This project provided hands-on experience with:

* Large Language Model Fine-Tuning
* Parameter Efficient Training (PEFT)
* LoRA & QLoRA
* Custom Dataset Engineering
* Prompt Formatting
* Quantized Model Training
* Hugging Face Ecosystem
* Story Generation using LLMs

---

# Acknowledgements

* Mistral AI
* Hugging Face
* TRL
* PEFT
* BitsAndBytes
* PyTorch
