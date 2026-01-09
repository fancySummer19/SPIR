# PER-CIR: Pseudo-word Enhanced with MLLMs Reasoning for Zero-Shot Composed Image Retrieval

This repository contains the official implementation of the paper **"Pseudo-word Enhanced with MLLMs Reasoning for ZS-CIR"**.

![Framework Overview](framework.png)

## 📝 Abstract

Composed Image Retrieval (CIR) lets users search for target images via a multimodal query including a reference image and a modification text. **Zero-Shot CIR (ZS-CIR)** aims to address the costly dependency on annotated triplets. Current ZS-CIR methods generally fall into two categories: textual inversion (often retains excessive visual noise) and training-free methods (often lose fine-grained visual details).

To overcome these issues, we propose **PER-CIR** (Pseudo-word Enhanced with MLLMs Reasoning). Our method leverages textual inversion to supplement visual details and enhances reasoning using MLLM-generated descriptions. To align the inference and training pipelines, we leverage MLLMs to process image-text pairs, automatically generating modification texts and corresponding target descriptions that serve as supervision signals.

## 🚦 Project Status

🔜 Full release after the official publication

| Component | Status | Timeline |
| :--- | :--- | :--- |
| Paper | ✅ Submitted | - |
| Code | ✅ Initial Release | Jan 2026 |

## 📂 Repository Structure

The code is organized as follows:

```
PER-CIR/
├── data/                  # Data directories
│   ├── Self-Supervised_Triplets/ # Generated training data
│   ├── CIRCO/             # CIRCO benchmark
│   ├── CIRR/              # CIRR benchmark (Optional)
│   └── FashionIQ/         # FashionIQ benchmark (Optional)
├── model/                 # Pre-trained models and checkpoints
├── result/                # Training and Inference logs/results
├── src/                   # Source code
│   ├── dataset.py         # Dataloaders
│   ├── train.py           # Main training script
│   ├── test.py            # Main evaluation script
│   ├── i2t_model.py       # Main Model architecture definition
│   ├── MHTransformer.py   # Multi-Head Transformer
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

### 1. Self-Supervised Multi-Perspective Triplet (Training)
Download the generated Self-Supervised Multi-Perspective Triplets and place them in `data/Self-Supervised_Triplets/`. This data corresponds to the self-supervised pre-training pipeline described in the paper.

### 2. Downstream Benchmarks (Evaluation)
- **CIRCO**: Place in `data/CIRCO/`

## 🚀 Training

To train the Pseudo-word Mapping Network using the generated self-supervised triplets.

### Step 1: Self-Supervised Triplet Generation
(Optional if you use pre-generated data)
We use MLLMs (e.g., Qwen2-VL) to generate triplets `(Image, Modification Text, Target Description)` from image-caption pairs to serve as ground truth for training.

### Step 2: Train the Mapping Network
Run the training script.

```bash
python src/train.py \
    --data-path data/Self-Supervised_Triplets/ \
    --batch-size 128 \
    --epochs 10 \
    --lr 4e-5 \
    --num-queries 24 \
    --lambda-ortho 0.8 \
    --output-dir result/train/
```

The model checkpoints will be saved in the specified output directory.

## 🧪 Inference and Evaluation

We evaluate PER-CIR on the CIRCO benchmark.

### Zero-Shot Evaluation (CIRCO Test Set)

```bash
python src/test.py \
    --dataset circo \
    --data-path data/CIRCO/ \
    --model-path model/FTI4CIR_model.pth \
    --eval-mode test
```

## 📄 License

This project is licensed under the MIT License.

## Credits
- Thanks to [FTI4CIR](https://github.com/ZiChao111/FTI4CIR) authors, our baseline code adapted from there.

