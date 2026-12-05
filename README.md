# Caltech-101 Image Classification: Classical ML vs. CNNs vs. Vision Transformers

A head-to-head comparison of five image-classification approaches on the 101-class **Caltech-101** benchmark, from a raw-pixel k-nearest-neighbours baseline to pretrained CNNs and Vision Transformers, plus systematic ablations on image resolution, augmentation, optimizer, learning rate and classification-head design.

**Author:** Radhika Sonthalia  
**Context:** Mini Project 1, graduate computer vision coursework at Harvard (Fall 2025). All experiments run in Google Colab.

📄 **[Read the full report (PDF)](report/Report_Caltech101_Image_Classification.pdf)**

---

## Highlights

- **Best model: ViT-B/32 (ImageNet-21k pretrained), 94.4% test accuracy** and 98.4% top-5 accuracy across 101 classes.
- Frozen, pretrained backbones (ResNet-50, EfficientNetV2-B3, ViT) all reach **92–94% accuracy**, versus **38.5%** for kNN on raw pixels and **55.4%** for a ViT trained from scratch.
- **Image resolution matters most**: going from 64×64 to 224×224 lifts ResNet-50 from 72.0% to 92.4% and EfficientNetV2-B3 from 78.3% to 93.4%.
- Optimizer choice is critical in a 10-epoch budget: SGD reaches only 68.7% on ResNet-50, against 92.4% with Adam.

## Results

All numbers are on the held-out **test set** (15% of the data, stratified).

| Model | Training | Accuracy | Top-5 Acc. | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| kNN (k = 6) | Raw 64×64 pixels | 0.385 | — | 0.179 | 0.338 |
| ViT (from scratch) | Trained from random init, 64×64 | 0.554 | 0.712 | 0.368 | 0.538 |
| ResNet-50 | Frozen ImageNet backbone + dense head | 0.924 | 0.983 | 0.884 | 0.923 |
| EfficientNetV2-B3 | Frozen ImageNet backbone + dense head | 0.934 | 0.988 | 0.914 | 0.932 |
| **ViT-B/32 (transfer)** | `google/vit-base-patch32-224-in21k` | **0.944** | 0.984 | **0.914** | **0.943** |

<p align="center">
  <img src="results/ViT_transfer_learning/my_training_plot.png" width="720" alt="Training and validation loss and accuracy curves for the transfer-learned ViT">
  <br><em>Training curves for the best model (ViT-B/32, transfer learning).</em>
</p>

### Ablation studies

**Input resolution** (Adam, augmentation on)

| Resolution | ResNet-50 acc. | EfficientNetV2-B3 acc. |
|---|---:|---:|
| 64×64 | 0.720 | 0.783 |
| 128×128 | 0.872 | 0.904 |
| 224×224 | 0.924 | 0.934 |

**Optimizer, learning rate and augmentation** (224×224)

| Setting | ResNet-50 acc. | EfficientNetV2-B3 acc. |
|---|---:|---:|
| Adam (baseline, with augmentation) | 0.924 | 0.934 |
| SGD instead of Adam | 0.687 | 0.899 |
| Higher learning rate (ResNet-50: 0.005) | 0.853 | — |
| No augmentation | 0.924 | 0.946 |

**Classification head** (ResNet-50, 224×224)

| Head | Layers | Accuracy |
|---|---|---:|
| `simple` | Dense(512) → Dense(256) → Dense(128) | 0.924 |
| `batchnorm` | Dense + BatchNorm per layer | 0.922 |
| `full` | Dense + BatchNorm + Dropout(0.2) per layer | 0.928 |

The simplest head performed on par with the regularised ones, so it was kept for the final models.

## Methods

**Dataset.** [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02): about 8,700 images across 101 object categories (the `BACKGROUND_Google` folder is excluded). Classes are highly imbalanced, from about 40 to 800 images per class, so the data were split **70 / 15 / 15** (train / validation / test) with stratification by class (`random_state=42`).

**Models**

| Model | Framework | Key settings |
|---|---|---|
| **kNN** | scikit-learn | Images resized to 64×64 and flattened; *k* chosen on the validation set (k = 6). |
| **ResNet-50** | Keras / TensorFlow | ImageNet weights, frozen backbone, custom dense head; Adam, lr 1e-4, batch 32, ≤10 epochs, early stopping (patience 5). |
| **EfficientNetV2-B3** | Keras / TensorFlow | Same setup as ResNet-50 with EfficientNet preprocessing; Adam, lr 1e-3. |
| **ViT from scratch** | Keras | 6×6 patches, 64-d embeddings, 8 transformer blocks with 4 attention heads, MLP head (2048 → 1024); AdamW, lr 1e-3, weight decay 1e-4. |
| **ViT-B/32 (transfer)** | PyTorch + HuggingFace + skorch | `google/vit-base-patch32-224-in21k` with a new 101-class head; AdamW, lr 1e-4, batch 8, early stopping (patience 4). |

Augmentation for the CNNs (training set only): small rotations and shifts, ±10% zoom, nearest fill.

**Metrics:** accuracy, top-5 accuracy, and precision / recall / F1 (macro and weighted), plus per-class reports and confusion matrices.

## Key takeaways

1. **Transfer learning dominates on a dataset of this size.** Frozen pretrained features beat both classical ML and training from scratch by a wide margin.
2. **Vision Transformers are data-hungry.** The same architecture family scores 55% from scratch and 94% when pretrained on ImageNet-21k.
3. **The transferred ViT handles rare classes best.** It has the highest macro F1, so its accuracy isn't driven only by the large classes.
4. **Resolution and optimizer matter more than head design.** Changes to the classification head moved accuracy by less than 1 point; resolution and optimizer moved it by 20 or more.

**Possible next steps:** fine-tune (unfreeze) the upper backbone layers, train for longer, and add class weighting or re-sampling for the rarest categories.

## Repository structure

```
├── notebooks/
│   ├── 01_kNN_baseline.ipynb                                   # classical baseline
│   ├── 02_transfer_learning_ResNet50_EfficientNetV2B3_ViT.ipynb # ResNet-50, EfficientNetV2-B3, ViT-B/32 + ablations
│   └── 03_ViT_from_scratch.ipynb                               # Vision Transformer built and trained from scratch
├── results/            # metrics CSVs, classification reports, confusion matrices, training curves
│   ├── kNN/
│   ├── ResNet50/       # one folder per configuration (resolution, optimizer, lr, head)
│   ├── EfficientNetV2B3/
│   ├── ViT_from_scratch/
│   └── ViT_transfer_learning/
├── report/
│   └── Report_Caltech101_Image_Classification.pdf  # full write-up with figures and per-class tables
└── requirements.txt
```

Folder names under `results/` encode the run configuration, e.g. `ResNet50_img224x224_lr0.0001_optadam_bs32_ep10_..._augTrue`.

## Running the notebooks

The notebooks were written for **Google Colab** with a GPU runtime.

| Notebook | Open |
|---|---|
| kNN baseline | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radhikasonthalia/Caltech101-Image-Classification/blob/main/notebooks/01_kNN_baseline.ipynb) |
| Transfer learning (ResNet-50, EfficientNetV2-B3, ViT) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radhikasonthalia/Caltech101-Image-Classification/blob/main/notebooks/02_transfer_learning_ResNet50_EfficientNetV2B3_ViT.ipynb) |
| ViT from scratch | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radhikasonthalia/Caltech101-Image-Classification/blob/main/notebooks/03_ViT_from_scratch.ipynb) |

1. Download Caltech-101 from the [Caltech data repository](https://data.caltech.edu/records/mzrjq-6wc02) and zip the `101_ObjectCategories` folder as `caltech-101.zip`.
2. Open a notebook in Colab and upload the zip when prompted (`files.upload()`); the notebooks unzip it to `/content/caltech-101`.
3. Run all cells. Metrics, plots and model checkpoints are written to `/content` and zipped for download.

Trained model weights (60–110 MB each) are not included in this repository.

To run locally instead, install the dependencies with `pip install -r requirements.txt` and point `dataset_root` at your copy of the dataset.
