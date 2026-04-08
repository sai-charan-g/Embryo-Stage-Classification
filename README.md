# Embryo Development Stage Classification

> **Ordinal-aware deep learning for IVF embryo staging** — comparing OrdinalFocalLoss vs Cross-Entropy across four CNN backbones.

---

## Overview

This project addresses a critical problem in assisted reproduction: automatically classifying embryo development stages from time-lapse microscopy images. Accurate staging is essential for selecting the most viable embryo for transfer in IVF procedures.

The core research question is whether an **ordinal-aware loss function** (OrdinalFocalLoss) outperforms standard Cross-Entropy on this naturally ordered, class-imbalanced classification task.

---

## Dataset

- **Source**: [Kaggle — Embryo Dataset](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset)
- **Structure**: Time-lapse image sequences from 704 unique embryos, paired with per-embryo phase annotation CSVs (`_phases.csv`)
- **Total frames collected**: 52,179 frame records (every 6th frame sampled per phase)
- **Classes**: 15 developmental stages (16 raw stages; `tHB` merged into `tEB`)

### Stage Labels

| Index | Stage | Biological Meaning |
|-------|-------|-------------------|
| 0  | tPB2  | Second polar body extrusion |
| 1  | tPNa  | Pronuclei appearance |
| 2  | tPNf  | Pronuclei fading |
| 3  | t2    | 2-cell stage |
| 4  | t3    | 3-cell stage |
| 5  | t4    | 4-cell stage |
| 6  | t5    | 5-cell stage |
| 7  | t6    | 6-cell stage |
| 8  | t7    | 7-cell stage |
| 9  | t8    | 8-cell stage |
| 10 | t9+   | 9+ cell stage |
| 11 | tM    | Morula |
| 12 | tSB   | Start of blastulation |
| 13 | tB    | Blastocyst |
| 14 | tEB   | Expanded blastocyst |

### Class Imbalance

The dataset is heavily imbalanced. `t9+` (8,681 frames) dominates while `t3` (1,031 frames) is the rarest class — an 8.4× imbalance ratio. Balanced class weights are computed and applied to both loss functions.

---

## Split Strategy

Splits are made at the **embryo level** (not frame level) to prevent data leakage:

| Split | Embryos | Frames (subsampled) |
|-------|---------|---------------------|
| Train | 492     | 15,000              |
| Val   | 106     | 3,300               |
| Test  | 106     | 3,300               |

Total: 704 embryos across a 70/15/15 split.

---

## Architecture

### Backbones

Four ImageNet-pretrained models are fine-tuned with custom classification heads:

| Model       | Input Size | Dropout | Batch Size | Notes |
|-------------|-----------|---------|------------|-------|
| MobileNetV3-Large | 224×224 | 0.35 | 64 | Lightweight, fast convergence |
| VGG16       | 224×224   | 0.45    | 64         | Deep sequential, 528M params |
| VGG19       | 224×224   | 0.45    | 64         | Deeper VGG variant |
| InceptionV3 | 299×299   | 0.40    | 32         | Separate pipeline; auxiliary loss used during training |

All models output 15-class logits. InceptionV3 uses its auxiliary classifier with a 0.4 weight during training.

### Training Configuration

- **Optimizer**: AdamW (lr=3e-4, weight_decay=1e-4)
- **Scheduler**: CosineAnnealingLR (T_max=epochs, eta_min=1e-6)
- **Epochs**: 5 per model per loss function
- **Gradient clipping**: max norm = 1.0
- **Hardware**: NVIDIA Tesla T4 GPU

---

## Loss Functions

### 1. OrdinalFocalLoss (Custom)

A three-component composite loss designed for this ordinal classification problem:

```
L_total = L_focal + 0.4 × L_ordinal_mae + 0.4 × L_wasserstein
```

- **Focal Loss**: Down-weights easy examples (γ=2.0); alpha-weighted by class frequencies to handle imbalance
- **Ordinal MAE**: Penalises predictions proportional to rank distance between predicted and true stage — a prediction of `t2` when truth is `t4` is penalised more than one off by one stage. Normalised by `(NUM_CLASSES - 1)`
- **Wasserstein-1 (CDF divergence)**: Penalises divergence between predicted and true cumulative distribution — ensuring the model respects the ordinal structure of the class sequence. Normalised by `NUM_CLASSES`

### 2. Cross-Entropy Baseline

Standard weighted cross-entropy with the same balanced class weights. Serves as the comparison baseline.

---

## Data Augmentation

**Training transforms:**
- Random horizontal flip
- Random vertical flip (p=0.2)
- Random rotation (±15°)
- Color jitter (brightness & contrast ±0.3)
- Gaussian blur (kernel=3)
- ImageNet normalization

**Evaluation transforms:**
- ToTensor + ImageNet normalization only (no augmentation)

---

## Results

### Final Test Performance Summary

| Model       | Ordinal Acc | Ordinal F1 | CE Acc | CE F1  | Winner  |
|-------------|------------|------------|--------|--------|---------|
| MobileNetV3 | 0.2855     | 0.3048     | 0.2858 | 0.3070 | CE      |
| VGG16       | 0.2845     | 0.2903     | 0.2845 | 0.2945 | CE      |
| VGG19       | 0.2582     | **0.2677** | 0.0315 | 0.0072 | Ordinal |
| InceptionV3 | 0.3003     | 0.3170     | **0.3061** | **0.3240** | CE |

**Best overall: InceptionV3 + CrossEntropy → Acc 0.3061, F1 0.3240**

### Best Model Classification Report (InceptionV3 + CE)

| Stage | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| tPB2  | 0.16      | 0.72   | 0.27     | 94      |
| tPNa  | 0.52      | 0.21   | 0.30     | 486     |
| tPNf  | 0.13      | 0.53   | 0.21     | 77      |
| t2    | 0.46      | 0.23   | 0.30     | 336     |
| t3    | 0.04      | 0.12   | 0.06     | 59      |
| t4    | 0.54      | 0.20   | 0.29     | 357     |
| t5    | 0.10      | 0.14   | 0.11     | 88      |
| t6    | 0.10      | 0.13   | 0.12     | 89      |
| t7    | 0.11      | 0.17   | 0.14     | 110     |
| t8    | 0.48      | 0.27   | 0.35     | 387     |
| t9+   | 0.67      | 0.44   | 0.53     | 520     |
| tM    | 0.36      | 0.44   | 0.40     | 181     |
| tSB   | 0.34      | 0.22   | 0.26     | 198     |
| tB    | 0.21      | 0.45   | 0.29     | 110     |
| tEB   | 0.28      | 0.46   | 0.35     | 208     |
| **accuracy** |  |  | **0.31** | 3300 |
| macro avg | 0.30 | 0.32 | 0.26 | 3300 |
| weighted avg | 0.43 | 0.31 | 0.32 | 3300 |

---

## Results Analysis

### 1. Overall Performance is Low — and Expected to Be

All models achieve ~28–31% accuracy on a 15-class problem where random chance is ~6.7%. While accuracy numbers appear modest, the task is genuinely difficult: many adjacent embryo stages are visually near-identical (e.g., t5 vs t6, tSB vs tB), and only 5 epochs of training were run. The models are still clearly learning signal above chance.

### 2. InceptionV3 is the Best Architecture

InceptionV3 consistently outperforms VGG16, VGG19, and MobileNetV3 across both loss functions. Its 299×299 input resolution (higher than the 224×224 used by others) likely helps preserve fine morphological details critical for embryo staging. The multi-scale Inception modules are also well-suited to capturing spatial features at multiple granularities.

### 3. Cross-Entropy Narrowly Wins on Most Models

Across 3 of 4 backbones, standard CE beats OrdinalFocalLoss by a small margin (~0.2–0.4% F1). The OrdinalFocalLoss does not harm performance significantly — but it also does not clearly help within 5 epochs. Possible reasons:

- **Insufficient training**: 5 epochs may not be enough for the ordinal regularisation terms to meaningfully reshape the loss landscape
- **Loss weighting**: The λ=0.4 for both ordinal MAE and Wasserstein terms may be diluting the focal signal
- **Imbalance already handled**: Balanced class weights in CE already partially address the core imbalance problem

### 4. VGG19 + CE is a Cautionary Result

VGG19 with Cross-Entropy essentially collapsed — final test accuracy of 3.15% and F1 of 0.0072, effectively worse than random. The training loss barely moved (2.71 → 2.71 across 5 epochs). This is a classic symptom of vanishing gradients or an incompatible learning rate for the deeper VGG19 architecture. VGG19 + OrdinalFocalLoss did not collapse (acc 0.2582, F1 0.2677), suggesting the multi-component ordinal loss provides a more stable gradient signal for deep VGG-style networks.

### 5. Per-Class Difficulty Patterns

Looking at the best model's classification report:

- **Best performing**: `t9+` (F1=0.53) — largest support class, visually distinct multi-cell cluster
- **Worst performing**: `t3`, `t5`, `t6`, `t7` — all with F1 ≤ 0.14. These are rare transitional stages with minimal visual change between them
- **High recall, low precision** classes like `tPB2` and `tPNf` suggest the model over-predicts these categories (casting a wide net)
- **High precision, low recall** classes like `tPNa`, `t4`, `t8` indicate the model is conservative — only predicting them when confident, but missing many true positives

### 6. What Would Improve Results

- **More epochs** (20–50): The loss curves show all models are still descending at epoch 5
- **Per-backbone learning rate tuning**: VGGs typically need lower LR (~1e-5) than MobileNet/Inception
- **Temporal context**: Since images are frames from video sequences, using sequence models (LSTM, Transformer over frame windows) would likely bring substantial gains
- **Higher resolution**: InceptionV3's advantage hints that 224×224 may be insufficient for subtle morphological differences
- **Stronger augmentation or mixup**: Especially for the rare transitional stages

---

## Project Structure

```
.
├── deep-learning-based-multi-model-classification-of.ipynb  # Main notebook
└── README.md
```

The dataset must be mounted at:
```
/kaggle/input/datasets/abhishekbuddiga06/embryo-dataset/
├── embryo_dataset/embryo_dataset/          # Per-embryo image folders
└── embryo_dataset_annotations/embryo_dataset_annotations/  # Phase CSVs
```

---

## Requirements

```
torch >= 2.0
torchvision
scikit-learn
pandas
numpy
Pillow
tqdm
```

Hardware: NVIDIA GPU strongly recommended (Tesla T4 used in experiments; ~80–100 minutes total training time).

---

## Usage

Run all cells sequentially in the notebook. The pipeline will:
1. Walk annotation CSVs and sample frames at stride=6
2. Split data at embryo level (70/15/15)
3. Train each of 4 backbones × 2 loss functions = 8 experiments
4. Print a final comparison table and classification report for the best model

To change the number of training epochs, modify `EPOCHS = 5` in Cell 15.

---

## Citation / Dataset

Dataset: [Embryo Dataset on Kaggle](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset) by abhishekbuddiga06.
