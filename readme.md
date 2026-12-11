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
| Epochs                | 2               |
| Batch Size            | 1               |
| Gradient Accumulation | 8               |
| Learning Rate         | 2e-4            |
| Loss Masking          | Continuation only |
| GPU                   | NVIDIA T4       |

---

# Training Summary

| Metric               | Value         |
| -------------------- | ------------- |
| Total Parameters     | 7.29 Billion  |
| Trainable Parameters | 41.94 Million |
| Trainable Percentage | 0.57%         |
| Train / Test Split   | 271 / 31 (seed 42) |
| Loss                 | Computed on continuation tokens only |
| Held-out Eval Loss (epoch 1 / 2) | 0.742 / 0.723 |

---

# Evaluation

**Question:** does QLoRA fine-tuning on 271 Hindi stories beat simply prompting the base model?

All three systems continue the same **31 held-out stories** with greedy decoding (reproducible). The base model is the same network with the LoRA adapter switched off.

| System | chrF++ ↑ | BERTScore F1 ↑ | Perplexity ↓ | Devanagari ratio ↑ | Avg words |
| ------ | -------- | -------------- | ------------ | ------------------ | --------- |
| Base, zero-shot | 0.20 | 0.614 | 2.61 | 0.000 | 94.0 |
| Base, 2-shot | 14.63 | 0.667 | — | 0.999 | 41.2 |
| **Fine-tuned (QLoRA)** | **20.03** | **0.730** | **2.11** | 0.997 | 38.2 |

* **chrF++**: character n-gram overlap with the reference continuation; suits Hindi better than BLEU.
* **BERTScore F1**: semantic similarity using multilingual BERT.
* **Perplexity**: how likely the model finds the real reference continuation (lower is better).
* **Devanagari ratio**: share of output characters in Hindi script; catches drift into English or garbage.
* **Base, 2-shot**: base model with two training stories shown as examples in the prompt, the strongest baseline that needs no training.

**Findings**

* **Zero-shot, the base model does not write Hindi at all.** Given a Hindi story, Mistral-7B continues in English (Devanagari ratio 0.000), so its chrF++ is near zero.
* **Two examples in the prompt fix the language** (ratio 0.999) and lift chrF++ to 14.6, the strongest baseline that needs no training.
* **QLoRA fine-tuning beats the 2-shot baseline on every metric:** chrF++ 14.6 → 20.0 (+37% relative), BERTScore F1 0.667 → 0.730, and perplexity on the real continuations 2.61 → 2.11 (−19%), without needing examples in the prompt.
* Held-out eval loss fell from 0.742 (epoch 1) to 0.723 (epoch 2) while tracking training loss, so the model is not overfitting the 271 training stories.

Evaluation settings: greedy decoding, max 200 new tokens, Colab T4. Trained with TRL 1.20 (see the T4 kernel note in the notebook).

Full outputs for all 31 stories: [`results/samples.csv`](results/samples.csv). Metrics: [`results/metrics.csv`](results/metrics.csv).

---

# Sample Output (held-out story, real model outputs)

Side-by-side outputs from all three systems for every test story are in [`results/samples.csv`](results/samples.csv).

---

# Repository Structure

```
MultiStory-HI
├── dataset/        # 302 Hindi context → continuation pairs
├── notebooks/      # training + evaluation notebook (Colab, T4)
├── models/         # how to load the LoRA adapter
├── results/        # metrics.csv, samples.csv, train_log.json
├── readme.md
└── requirements.txt
```

---

# Future Improvements

* Expand dataset to 5,000+ Hindi stories
* Support Tamil and Telugu
* Human evaluation for story coherence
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
