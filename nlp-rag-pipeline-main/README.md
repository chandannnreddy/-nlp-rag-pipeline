# Domain-Specific Q&A Using RAG (Retrieval-Augmented Generation)

> **Course:** Applied Natural Language Processing — Semester Project  
> **Domain:** AI / Machine Learning  
> **Runtime:** Google Colab (Free Tier) · T4 GPU

A complete end-to-end **Retrieval-Augmented Generation (RAG)** pipeline that answers technical AI/ML questions by grounding responses in a curated set of academic PDFs — eliminating hallucinations through evidence-based retrieval.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Knowledge Base](#knowledge-base)
- [Tech Stack](#tech-stack)
- [Setup & Usage](#setup--usage)
- [Evaluation](#evaluation)
- [Results](#results)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

Standard language models answer questions from parametric memory, which can produce hallucinations or outdated information. This project implements a RAG system that:

1. **Ingests** 6 academic AI/ML PDFs into a searchable vector store
2. **Retrieves** the most relevant passages for any user query using semantic similarity
3. **Generates** accurate, context-grounded answers using FLAN-T5-large

Two pipeline variants are implemented — a standard RAG (v1) and a sentence-focused RAG (v2) — and evaluated against a no-retrieval baseline using ROUGE-L and cosine semantic similarity.

---

## Pipeline Architecture

```
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌────────────────┐
│  6 AI/ML    │───▶│ Text Extract │───▶│  Chunking  │───▶│  Embedding     │
│  PDFs       │    │ + Cleaning   │    │ (220 words,│    │ (MiniLM-L6-v2) │
└─────────────┘    └──────────────┘    │ 40 overlap)│    │  384-dim       │
                                       └────────────┘    └───────┬────────┘
                                                                 │
                                                                 ▼
┌─────────────┐    ┌──────────────┐    ┌────────────┐    ┌────────────────┐
│  Generated  │◀───│  FLAN-T5     │◀───│  Prompt    │◀───│  FAISS Index   │
│  Answer     │    │  -large      │    │  Building  │    │ (IndexFlatIP)  │
└─────────────┘    └──────────────┘    └────────────┘    └────────────────┘
                                            ▲
                                            │
                                       ┌────────────┐
                                       │  User      │
                                       │  Query     │
                                       └────────────┘
```

**Flow:**  
PDFs → Extract Text → Clean → Chunk → Embed → Store in FAISS → User Query → Embed Query → Retrieve Top-k Chunks → Build Prompt → FLAN-T5-large generates Answer

---

## Knowledge Base

Six academic documents covering core AI/ML topics:

| # | Document | Description |
|---|----------|-------------|
| 1 | `attention_is_all_you_need.pdf` | Original Transformer paper (Vaswani et al., 2017) |
| 2 | `cnn_transformers_intro.pdf` | Introduction to CNNs and Transformers |
| 3 | `cs224n_merged_notes.pdf` | Stanford CS224N (NLP) merged lecture notes |
| 4 | `cs224n_transformers_2024.pdf` | CS224N Transformers lecture (2024 edition) |
| 5 | `cs231n_full_notes.pdf` | Stanford CS231N (Computer Vision) full notes |
| 6 | `neural_networks_backprop.pdf` | Neural networks & backpropagation notes |

> **Note:** PDFs are not included in this repository due to copyright. Place them in the `data/` directory before running.

---

## Tech Stack

| Component | Model / Library | Details |
|-----------|----------------|---------|
| **Embeddings** | `all-MiniLM-L6-v2` | 384-dim, fast, high quality-to-size ratio |
| **Vector Store** | FAISS `IndexFlatIP` | Exact cosine similarity search |
| **Generator** | `google/flan-t5-large` | ~780M params, instruction-tuned |
| **PDF Parsing** | PyPDF2 | Lightweight, no system dependencies |
| **Evaluation** | ROUGE-L + Cosine Sim | Lexical + semantic metrics |
| **Framework** | PyTorch + HuggingFace Transformers | Deep learning backend |

---

## Setup & Usage

### Option A — Google Colab (Recommended)

1. Upload `RAG.ipynb` to Google Colab.
2. Place the 6 PDFs in your Google Drive at `MyDrive/rag_project/data/`.
3. Enable a **T4 GPU** runtime: `Runtime → Change runtime type → T4 GPU`.
4. Run all cells top to bottom.

### Option B — Local Environment

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/rag-ai-ml-qa.git
cd rag-ai-ml-qa

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place your PDFs inside the data/ folder

# 5. Launch Jupyter
jupyter notebook RAG.ipynb
```

> A CUDA-capable GPU is strongly recommended. On CPU, embedding and generation steps will be significantly slower.

---

## Evaluation

The system is evaluated on **8–10 domain-specific questions** comparing three systems:

| System | Description |
|--------|-------------|
| **RAG v1** | Full-chunk retrieval with token-budgeted context |
| **RAG v2** | Sentence-focused retrieval (most relevant sentences extracted per chunk) |
| **Baseline** | FLAN-T5-large with no retrieval context |

### Metrics

- **ROUGE-L** — Longest common subsequence overlap with reference answers (lexical)
- **Cosine Semantic Similarity** — MiniLM embedding similarity with reference answers (semantic)

---

## Results

| System | ROUGE-L | Cosine Similarity |
|--------|---------|-------------------|
| Baseline (no RAG) | lower | lower |
| RAG v1 (chunk retrieval) | improved | improved |
| RAG v2 (sentence retrieval) | best | best |

> Exact numbers are generated when the notebook is executed end-to-end.

---

## Project Structure

```
rag-ai-ml-qa/
├── RAG.ipynb           # Main notebook — full pipeline implementation & evaluation
├── requirements.txt    # Python dependencies
├── data/               # Place PDF knowledge-base files here (not tracked by git)
│   ├── attention_is_all_you_need.pdf
│   ├── cnn_transformers_intro.pdf
│   ├── cs224n_merged_notes.pdf
│   ├── cs224n_transformers_2024.pdf
│   ├── cs231n_full_notes.pdf
│   └── neural_networks_backprop.pdf
├── .gitignore
└── README.md
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

*Built as part of Applied Natural Language Processing coursework, February 2026.*
