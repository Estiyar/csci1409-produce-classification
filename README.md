# CSCI1409 Final Project — Option A: Produce Classification on Real Phone Photos

## 1. Project Overview
This project addresses 5-class image classification of fresh fruits and vegetables (`apple`, `cucumber`, `orange`, `potato`, `tomato`) on real-world smartphone photos. The goal is to evaluate transfer learning by comparing a small CNN trained from scratch against a fine-tuned pretrained ResNet18, a frozen feature extractor, and regularization ablations.

## 2. Data Sources
- **Training & Validation Data:** [Fruits and Vegetables Dataset (Freshness)](https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset) (Mukhiddinov, M., Muminov, A., & Cho, J., 2022, *Sensors* 22(21), 8192 / Kaggle).
  - Only the 5 fresh classes (`fresh apple`, `fresh cucumber`, `fresh orange`, `fresh potato`, `fresh tomato`) are used and renamed to match the test set.
  - Exact duplicates are removed via MD5 hashing before performing a stratified 80% / 20% train-validation split.
- **Test Set (`test_set/`):** 164 real smartphone photos collected and labeled manually by the author. Original `.HEIC` files with EXIF metadata are preserved locally for defense verification; resized `.jpg` copies (max 512px, quality 85%) are committed to this repository prior to any model training.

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
1. **Single-class assignment:** Each image is assigned to one of the 5 classes (`apple`, `cucumber`, `orange`, `potato`, `tomato`) based on the primary produce item in the foreground.
2. **Edge cases:**
   - *Multiple items in frame:* Photos showing a crate or pile of a single produce type (e.g., multiple cucumbers or tomatoes) are labeled as that class. Photos containing mixed produce classes in the foreground are excluded.
   - *Partial occlusion:* Items held in hand or partially obscured by a crate grid are kept as long as the item is clearly recognizable to a human.
   - *Quality control:* Blurry shots and exact duplicates were removed prior to the initial commit.
3. **Privacy:** All images were inspected to ensure no recognizable faces, names, or personal information appear in the background.

### Labeling Examples
- `test_set/cucumber/cucumber_001.jpg`: Single cucumber held in hand against a store aisle background → `cucumber`.
- `test_set/cucumber/cucumber_021.jpg`: Single cucumber resting on a black plastic crate grid → `cucumber`.
- `test_set/cucumber/cucumber_023.jpg`: Multiple cucumbers arranged in a wooden crate → `cucumber`.

## 4. Reproducibility & Experiments
*(To be updated after model training and final evaluation on `test_set/`.)*
