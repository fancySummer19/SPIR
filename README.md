# PER-CIR: Pseudo-word Enhanced with MLLMs Reasoning for Zero-Shot Composed Image Retrieval

This repository contains the official implementation of the paper **"Pseudo-word Enhanced with MLLMs Reasoning for ZS-CIR"**.

![Framework Overview](docs/framework.png)
*(Note: Please upload the framework diagram from your paper to a `docs/` folder or update this link to an online image)*

## 📝 Abstract

Composed Image Retrieval (CIR) lets users search for target images via a multimodal query including a reference image and a modification text. **Zero-Shot CIR (ZS-CIR)** aims to address the costly dependency on annotated triplets. Current ZS-CIR methods generally fall into two categories: textual inversion (often retains excessive visual noise) and training-free methods (often lose fine-grained visual details).

To overcome these issues, we propose **PER-CIR** (Pseudo-word Enhanced with MLLMs Reasoning). Our method leverages textual inversion to supplement visual details and enhances reasoning using MLLM-generated descriptions. To align the inference and training pipelines, we leverage MLLMs to process image-text pairs, automatically generating modification texts and corresponding target descriptions that serve as supervision signals.

## 📂 Repository Structure

The code is organized as follows:

```
PER-CIR/
├── data/                  # Data directories
│   ├── cc/                # Conceptual Captions data for training
│   ├── CIRCO/             # CIRCO benchmark
│   ├── CIRR/              # CIRR benchmark
│   └── FashionIQ/         # FashionIQ benchmark
├── model/                 # Pre-trained models and checkpoints
├── result/                # Training and Inference logs/results
├── src/                   # Source code
│   ├── dataset.py         # Dataloaders for CC, CIRR, CIRCO, FashionIQ
│   ├── train.py           # Main training script (Pseudo-word mapping network)
│   ├── test.py            # Main evaluation script
│   ├── i2t_model.py       # Main Model architecture definition
│   ├── MHTransformer.py   # Multi-Head Transformer for pseudo-word extraction
│   ├── utils.py           # Utility functions
│   └── ...
└── README.md
```

## 🛠️ Environment Setup

We recommend using Anaconda to manage the environment.

```bash
conda create -n per-cir python=3.9
conda activate per-cir

# Install PyTorch (Please adjust cuda version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install clip transformers pandas tqdm
# (See requirements.txt for full list if available)
```

## 💾 Data Preparation

Please download the datasets and organize them in the `data/` folder as follows:

### 1. Conceptual Captions (Training)
Download the Conceptual Captions dataset (or your subset) and place it in `data/cc/`. This is used for the self-supervised pre-training pipeline described in the paper.

### 2. Downstream Benchmarks (Evaluation)
- **CIRR**: Place in `data/CIRR/`
- **CIRCO**: Place in `data/CIRCO/`
- **FashionIQ**: Place in `data/FashionIQ/`

## 🚀 Training

To train the Pseudo-word Mapping Network using the generated self-supervised triplets.

### Step 1: Self-Supervised Triplet Generation
(Optional if you use pre-generated data)
We use MLLMs (e.g., Qwen2-VL) to generate triplets `(Image, Modification Text, Target Description)` from image-caption pairs to serve as ground truth for training.

### Step 2: Train the Mapping Network
Run the training script.

```bash
python src/train.py \
    --data-path data/cc/ \
    --batch-size 128 \
    --epochs 60 \
    --lr 4e-5 \
    --num-queries 24 \
    --lambda-ortho 0.8 \
    --output-dir result/train/
```

The model checkpoints will be saved in the specified output directory.

## 🧪 Inference and Evaluation

We evaluate PER-CIR on three benchmarks: CIRCO, CIRR, and FashionIQ.

### Zero-Shot Evaluation (CIRCO Test Set)

```bash
python src/test.py \
    --dataset circo \
    --data-path data/CIRCO/ \
    --model-path model/FTI4CIR_model.pth \
    --eval-mode test
```

### Zero-Shot Evaluation (CIRR Test Set)

```bash
python src/test.py \
    --dataset cirr \
    --data-path data/CIRR/ \
    --model-path model/FTI4CIR_model.pth \
    --eval-mode test
```

### Zero-Shot Evaluation (FashionIQ Validation Set)

```bash
python src/test.py \
    --dataset fashioniq \
    --data-path data/FashionIQ/ \
    --model-path model/FTI4CIR_model.pth \
    --eval-mode val
```

## 📜 Results

PER-CIR achieves state-of-the-art performance on ZS-CIR benchmarks.

| Method | CIRCO (mAP@5) | CIRR (Recall@1) | FashionIQ (Avg R@50) |
| :--- | :---: | :---: | :---: |
| **PER-CIR (Ours)** | **21.03** | **27.47** | **53.46** |

*(For detailed results regarding subsets and comparisons with baselines like Pic2Word, SEARLE, CIReVL, please refer to the experimental section of our paper.)*

## 🔗 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{per_cir_2025,
  title={Pseudo-word Enhanced with MLLMs Reasoning
