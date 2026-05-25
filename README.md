# NER Benchmark System: BERT vs BiLSTM-CRF

<div align="center">
<img src="imgs/ner_desc.png" alt="Description" width="650" style="display: block; margin: 0 auto;">   
</div>

This project provides a complete pipeline to train, evaluate, and benchmark two popular architectures for Named Entity Recognition (NER): a pre-trained **BERT** model and a **BiLSTM-CRF** model. It aims to provide a fair and comprehensive comparison between the two approaches across multiple dimensions, including accuracy, F1-score, inference latency, training throughput, and peak memory usage.

## Table of Contents
1. [Architecture & Design](#architecture--design)
2. [Project Structure](#project-structure)
3. [Dataset](#dataset)
4. [Installation](#installation)
5. [Usage](#usage)
    - [Data Preprocessing](#data-preprocessing)
    - [Training](#training)
    - [Benchmarking](#benchmarking)
6. [Configuration](#configuration)
7. [Results](#results)

## Architecture & Design
This project was built to compare a classic, legacy architecture against a modern transformer-based model. The goal is to observe not just the difference in predictive performance (accuracy, F1-score), but to deeply analyze how they differ at the hardware level (memory footprints, inference latency, and throughput).

### BiLSTM-CRF (Legacy Architecture)
The project features a custom implementation of a Bidirectional LSTM coupled with a Conditional Random Field (CRF) layer. 
- **Handling Out-Of-Vocabulary (OOV)**: Traditional word embeddings struggle with unseen words. This model solves the OOV problem by running a dedicated character-level LSTM over every word. The final hidden state of this character LSTM is concatenated with the pre-trained FastText word embeddings, ensuring the model always has a meaningful representation for any word, even if it has never seen it before.
- **Sequence Consistency**: While the BiLSTM captures contextual features for each word, treating each token prediction independently can lead to invalid sequences (e.g., predicting an `I-PER` tag without a preceding `B-PER` tag). The CRF layer on top of the BiLSTM explicitly models the transition probabilities between tags, ensuring strict consistency across the entire sequence prediction.

### BERT (Modern Architecture)
In contrast to the explicit sequential processing of the BiLSTM, we use a pre-trained `bert-base-cased` model fine-tuned for token classification. BERT relies on self-attention mechanisms to globally process the sequence, utilizing word-piece tokenization to natively handle rare or unseen words without needing a separate character-level model. Benchmarking these two allows us to understand the computational cost of self-attention versus recurrent sequential processing.

## Project Structure
```text
ner_system/
├── benchmark/
│   ├── bench.py               # Main benchmarking script
│   └── bench_utils.py         # Utilities for visualization and environment setup
├── data/
│   ├── raw/                   # Raw CoNLL data and FastText vectors (to be placed here)
│   └── processed/             # Pickled dataframes and embedding matrices
├── models/
│   ├── bert/                  # BERT training and setup scripts
│   └── bilstm_crf/            # BiLSTM-CRF model definition and training scripts
├── resources/
│   ├── config.py              # Configuration parsing and global constants
│   ├── data_cls.py            # PyTorch Dataset classes
│   ├── evaluate.py            # Evaluation logic and metrics calculation
│   └── process_data.py        # Raw data parser and vocabulary generator
└── README.md
```

## 💾 Dataset
The system is designed to work with CoNLL-formatted datasets (e.g., CoNLL-2003 NER).

You can find the datasets at:  
🔹[CoNLL 2003 (englisg version)](https://www.kaggle.com/datasets/alaakhaled/conll003-englishversion)  
🔹[fasttext-wikinews](https://www.kaggle.com/datasets/facebook/fasttext-wikinews)  

1. Place your raw dataset files (`train.txt`, `valid.txt`, `test.txt`) inside the `data/raw/` directory.
2. Download the FastText vectors (`wiki-news-300d-1M.vec`) and place them in `data/raw/`.

## Installation
Ensure you have Python 3.9+ installed. Install the required dependencies:

```bash
pip install torch transformers pandas numpy seqeval pytorch-crf pyyaml tqdm matplotlib
```
Then, clone the repository:
```bash
git clone https://github.com/AhmeDHasan-110/ner_system.git
```

## Usage
First, navigate to the project directory (e.g, _~/Desktop/cloned_repos/ner_system_) and make sure to place the CoNLL dataset text files and the FastText embeddings file in the correct directory as mentioned in [Dataset](#dataset)

### 1️⃣ Data Preprocessing
Before training, you need to parse the raw CoNLL files and build the vocabulary and filtered embeddings matrix:
```bash
python -m resources.process_data
```
This will generate `.pkl` files inside the `data/processed/` directory.

### 2️⃣ Training
You can train either model independently. Model hyperparameters are controlled via their respective `.yml` configuration files.

**Train BERT:**
```bash
python -m models.bert.train
```

**Train BiLSTM-CRF:**
```bash
python -m models.bilstm_crf.train
```

### 3️⃣ Benchmarking
Once both models are trained and their checkpoints are saved in their respective `results/` directories, you can run the benchmark suite to compare them.

```bash
python -m benchmark.bench --test --benchmark
```
*   `--test`: Evaluates the models on the test set and saves the classification reports.
*   `--benchmark`: Runs the PyTorch profiler to measure inference latency, memory peak, and throughput, outputting a comparative bar chart.

## Configuration
Hyperparameters are easily adjustable via YAML files:
- **BERT**: Edit `models/bert/bert_config.yml` (learning rate, batch size, dropout, etc.).
- **BiLSTM-CRF**: Edit `models/bilstm_crf/bilstm_config.yml` (hidden sizes, embedding dimensions, learning rate, etc.).

## 📊 Results

<div align="center">
<img src="benchmark/benchmark_results.png" alt="Description" width="800" style="display: block; margin: 0 auto;">   
</div>

### Benchmark Analysis: BERT vs. BiLSTM-CRF
**Environment:** Kaggle (NVIDIA T4 GPU) | Batch Size: 32

In this section we break down the benchmark results between the fine-tuned BERT model and the BiLSTM-CRF (with learned FastText embeddings) on the CoNLL dataset.

#### 1. Performance (F1-Score, Accuracy, Loss)
**Results:** BERT slightly outperforms in Entity F1-Score (0.91 vs. 0.89) and Accuracy (98.18% vs. 98.13%), with a substantially lower validation loss (0.09 vs. 1.20).

**Why:** BERT generates dynamic, contextualized embeddings via self-attention, allowing it to handle complex sentence structures better than the static FastText embeddings used by the BiLSTM.

#### 2. Training Dynamics
**Results:** The BiLSTM-CRF trains faster (7,900 vs. 5,673 Tokens/Sec) and requires less VRAM (1,471 MB vs. 3,858 MB).

**Why:** BERT’s deep, multi-layer architecture contains millions of parameters. Calculating gradients for these layers during backpropagation requires storing massive activation tensors, increasing memory footprint and slowing down batch times compared to the shallower BiLSTM.

#### 3. Inference Efficiency
**Results:** BERT is faster during inference (74.75ms vs. 97.87ms latency) and uses less memory (608 MB vs. 1,347 MB).

**Why:** Transformers process tokens in parallel, whereas the CRF layer in the BiLSTM relies on Viterbi decoding—a sequential, dynamic programming algorithm that creates a computational bottleneck on GPUs. The BiLSTM's higher memory usage is likely due to loading large, static FastText vocabulary matrices compared to BERT’s smaller sub-word vocabulary.

#### 4. Architectural Footprint
**Results:** BERT’s model size on disk is nearly 10x larger (410.94 MB vs. 44.30 MB).

**Why:** BERT requires storing weights for 12 layers of multi-head attention and dense networks. The BiLSTM-CRF's footprint is minimal, consisting mostly of recurrent weights and task-specific embeddings.