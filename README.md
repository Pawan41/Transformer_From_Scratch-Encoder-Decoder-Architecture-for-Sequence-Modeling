# Transformer_From_Scratch-Encoder-Decoder-Architecture-for-Sequence-Modeling
From-scratch implementation of a Transformer encoder–decoder for sequence-to-sequence modeling, including custom attention, positional encoding, padding, and autoregressive decoding

# Transformer From Scratch: Encoder–Decoder Architecture for Sequence Modeling

This project implements a **Transformer encoder–decoder architecture completely from scratch** using PyTorch, without relying on `nn.Transformer` or high-level APIs.  
The goal is to deeply understand and implement the **core mathematical and architectural components** of Transformers.

---

## 🚀 Project Overview

The Transformer model is built end-to-end for a **sequence-to-sequence learning task** using a synthetic toy dataset.

**Example task (Reverse Sequence):**
- Input:  `i love animals`
- Output: `animals love i`

This setup allows focusing on **architecture, attention mechanisms, and training dynamics**, rather than dataset complexity.

---

## 🧠 Key Learning Objectives

- Understand how **Query, Key, and Value (QKV)** vectors are constructed and used
- Learn why **scaled dot-product attention** works
- Implement **multi-head attention** and understand projection subspaces
- Understand the role of **positional encoding**
- Learn why **stacking encoder/decoder layers improves representation**
- Handle **variable-length sequences using padding**
- Debug real-world training issues such as early `<eos>` prediction

---

## 🏗️ Architecture Implemented

The following components are implemented **from scratch**:

### Encoder
- Token Embedding
- Sinusoidal Positional Encoding
- Multi-Head Self-Attention
- Feed Forward Network
- Residual Connections + Layer Normalization

### Decoder
- Masked Multi-Head Self-Attention
- Encoder–Decoder Attention
- Feed Forward Network
- Residual Connections + Layer Normalization
- Autoregressive decoding during inference

---

## 📁 Project Structure


---

## 🔧 Tech Stack

- **Python**
- **PyTorch** (no `nn.Transformer`)
- **NumPy**
- **Matplotlib / Seaborn** (optional: attention visualization)

---

## 📦 Installation

### 1️⃣ Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 🏋️ Training the Model
```bash
python train.py
```

### 🔍 Running Inference
```bash
python inference.py
```

