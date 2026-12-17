# CSCI1409 Final Project — Option A: Produce Classification on Real Phone Photos

## 1. Project Overview
This project investigates transfer learning for 5-class fresh produce classification (`apple`, `cucumber`, `orange`, `potato`, `tomato`) evaluated on real-world smartphone photos. We compare a 4-block CNN trained from scratch against a fine-tuned pretrained ResNet18, a frozen feature extractor, a no-augmentation ablation, and a high-learning-rate negative control.

## 2. Data Sources & Preprocessing
- **Training & Validation Data:** [Fruits and Vegetables Dataset (Freshness)](https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset) (Mukhiddinov et al., 2022, *Sensors* 22(21), 8192 / Kaggle).
  - Only the 5 fresh classes (`FreshApple`, `FreshCucumber`, `FreshOrange`, `FreshPotato`, `FreshTomato`) are extracted and renamed to match `test_set/`.
  - **Deduplication & Split:** 30 exact duplicate images were detected and removed via MD5 hashing prior to splitting, leaving **3,017 unique valid images** split into a stratified 80% train / 20% validation set (`splits.csv`, `random_state=42`).
- **Test Set (`test_set/`):** 164 real smartphone photos collected and labeled manually by the author. Original `.HEIC` files with EXIF metadata are preserved locally for defense verification; resized `.jpg` copies (max 512px, quality 85%) were committed to this repository before any model training and never modified.

### Test Set Distribution
| Class | Image Count |
| :--- | :---: |
| `apple` | 32 |
| `cucumber` | 30 |
| `orange` | 34 |
| `potato` | 32 |
| `tomato` | 36 |
| **Total** | **164** |

## 3. Labeling Rules
1. **Single-class assignment:** Each image is assigned to one of the 5 classes based on the primary foreground produce item.
2. **Edge cases:**
   - *Multiple items in frame:* Photos showing a crate or pile of a single produce type are labeled as that class; mixed-class foregrounds are excluded.
   - *Partial occlusion:* Items held in hand or resting on a crate grid are kept as long as they are clearly recognizable to a human.
   - *Quality control:* Blurry shots and exact duplicates were removed prior to the initial commit.
3. **Privacy:** All photos were inspected to ensure no recognizable faces, names, or personal data appear in the background.

### Labeling Examples
- `test_set/cucumber/cucumber_001.jpg`: Single cucumber held in hand against a store aisle background → `cucumber`.
- `test_set/cucumber/cucumber_021.jpg`: Single cucumber resting on a black plastic crate grid → `cucumber`.
- `test_set/cucumber/cucumber_023.jpg`: Multiple cucumbers arranged in a wooden crate → `cucumber`.

## 4. Experimental Results
All models were trained on Google Colab (NVIDIA T4 GPU) using `CrossEntropyLoss` and `Adam` (`224×224` input, ImageNet normalization). Best checkpoints were selected strictly by validation Macro-F1 and evaluated once on `test_set/`.

### Summary Across 3 Random Seeds (`42, 123, 2024`)
| Model | Test Accuracy (mean ± std) | Test Macro-F1 (mean ± std) |
| :--- | :---: | :---: |
| **Baseline CNN (scratch)** | `0.5589 ± 0.0701` | `0.5208 ± 0.0692` |
| **Fine-tuned ResNet18** | **`0.9004 ± 0.0154`** | **`0.8910 ± 0.0181`** |

### All 9 Runs (`experiment_log.csv`)
| Run Name | Model | Seed | LR | Epochs | Aug | Val Macro-F1 | Test Acc | Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn_seed42` | SimpleCNN | 42 | 1e-3 | 10 | Yes | 0.9582 | 0.5610 | 0.5453 |
| `cnn_seed123` | SimpleCNN | 123 | 1e-3 | 10 | Yes | 0.9636 | 0.6280 | 0.5744 |
| `cnn_seed2024` | SimpleCNN | 2024 | 1e-3 | 10 | Yes | 0.9604 | 0.4878 | 0.4426 |
| `resnet18_ft_seed42` | ResNet18 (FT) | 42 | 1e-4 | 8 | Yes | 0.9967 | 0.8841 | 0.8715 |
| `resnet18_ft_seed123` | ResNet18 (FT) | 123 | 1e-4 | 8 | Yes | 0.9984 | 0.9024 | 0.8943 |
| **`resnet18_ft_seed2024`** | **ResNet18 (FT)** | **2024** | **1e-4** | **8** | **Yes** | **0.9984** | **0.9146** | **0.9073** |
| `resnet18_frozen_seed42` | ResNet18 (Frozen) | 42 | 1e-3 | 8 | Yes | 0.9868 | 0.8354 | 0.7981 |
| `resnet18_noaug_seed42` | ResNet18 (No Aug) | 42 | 1e-4 | 8 | No | 0.9967 | 0.8780 | 0.8557 |
| `resnet18_neg_highlr_seed42` | ResNet18 (High LR) | 42 | 0.1 | 8 | Yes | 0.8280 | 0.4268 | 0.3734 |

### Key Findings & Error Analysis
- **Transfer Learning & Domain Shift:** The scratch CNN achieves ~0.96 Val Macro-F1 on studio-like Kaggle images but drops to 0.5208 on real phone photos. Full fine-tuning of ResNet18 bridges this gap (+37.0% Macro-F1 over baseline) and outperforms the frozen feature extractor by +7.3% on the same seed (`0.8715` vs `0.7981`).
- **Regularization & Negative Result:** Removing data augmentation (`resnet18_noaug_seed42`) lowers Test Macro-F1 from `0.8715` to `0.8557`. Training with an excessively high learning rate (`lr=0.1`) destroys pretrained representations and collapses Test Macro-F1 to `0.3734`.
- **Error Analysis (`error_analysis/misclassified_grid.png`):** On the best model (`resnet18_ft_seed2024`), 4 out of 5 classes (`cucumber`, `orange`, `potato`, `tomato`) achieve **100% accuracy**. All 14 errors occur on `apple` (13 misclassified as `potato`, 1 as `orange`), primarily due to yellow/spotted apple varieties in store lighting resembling potato color and texture, plus hand/background clutter.

![Loss Curves](plots/loss_curves.png)
![Confusion Matrices](plots/confusion_matrices.png)

## 5. Repository Structure & Reproducibility
```text
├── csci1409_training.ipynb      # Full Colab training & evaluation notebook
├── demo.py                      # Single-image inference demo (<5s)
├── recompute_metrics.py         # Recompute metrics from saved CSV predictions
├── experiment_log.csv           # Full log of all 9 runs
├── splits.csv                   # Deduplicated 80/20 train/val split
├── requirements.txt             # Pinned Python dependencies
├── weights/
│   └── resnet18_ft_seed2024.pth # Best fine-tuned ResNet18 weights
├── predictions/                 # Test set predictions CSV for every run
├── plots/                       # Loss curves and confusion matrices
├── error_analysis/              # Misclassified CSV and visual error grid
└── test_set/                    # Locked 164-image real phone test set

# 1. Install dependencies
pip install -r requirements.txt

# 2. Recompute metrics for any run without re-running the model
python recompute_metrics.py predictions/resnet18_ft_seed2024.csv

# 3. Run single-image inference demo
python demo.py test_set/tomato/tomato_001.jpg


