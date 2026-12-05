# Deep Learning to Improve Breast Cancer Detection on Screening Mammography

**Problem.** Mammograms are large, high-resolution images in which a lesion often covers only a tiny area. Whole-image labels alone give a model very little signal about *where* to look, which makes end-to-end training hard with limited data.

**Approach.** A two-step strategy on the CBIS-DDSM dataset: first train **patch classifiers** (ResNet50, VGG16) on small regions around annotated lesions, then convert them into **whole-image classifiers** by adding ResNet blocks, global average pooling and a classification head on top. Two patch-sampling strategies were compared, and every whole-image result is reported with bootstrapped 95% confidence intervals.

Carried out at the Machine Learning and Data Analytics Lab (MaD Lab), FAU Erlangen-Nürnberg.

---

## Results

| Model | Task | Result |
|---|---|---|
| ResNet50 | Patch classification (5 classes) | **90.2% accuracy** |
| VGG16 | Patch classification (5 classes) | **89.0% accuracy** |
| ResNet50 | Whole-image classification | 71.4% accuracy |
| VGG16 | Whole-image classification | 72.0% accuracy |
| ResNet50 whole-image, S1 → S10 patches | Per-image AUC | **0.76 → 0.79** |

**Key finding:** training the patch classifier on **S10** (10 overlapping patches per lesion) instead of **S1** (one patch per lesion) gave the whole-image classifier richer features and a higher AUC. Heatmaps of the best models concentrated on the annotated lesion regions, while scattered heatmaps went together with lower AUCs.

---

## Method

**Data pre-processing**
- Mapped regions of interest (ROIs) to their mammograms using the CBIS-DDSM CSV metadata
- Built separate train and test sets for calcifications and masses, then combined them
- Converted images to PNG and resized them to 1152 × 896 pixels

**Patch datasets**
- **S1:** one patch centred on each ROI plus one background patch
- **S10:** 10 patches sampled around each ROI with at least 90% overlap, plus background patches
- 5 classes: background, benign mass, malignant mass, benign calcification, malignant calcification

**Patch classifier training (3 stages)**
1. Train the final layer for 3 epochs (learning rate 1e-3)
2. Unfreeze the top layers and train for 10 epochs (1e-4)
3. Unfreeze all layers and train for 37 epochs (1e-5)

**Whole-image classifier training (2 stages)**
1. Train the new top layers for 30 epochs (1e-4, weight decay 0.001)
2. Train all layers for 20 epochs (1e-5, weight decay 0.01)

**Evaluation**
- Per-image AUC on an independent test set, with 95% confidence intervals from 3,000 bootstrap iterations
- Compared several top-layer configurations, e.g. [512-512-2048] × 1, [512-512-1024] × 2, [64-64-256] × 2, [256-256-256] × 1, and different pooling sizes in the fully connected head
- Heatmaps to check which image regions drive the predictions

---

## Repository structure

```
├── Scripts/            # Pre-processing notebooks and training scripts
│   ├── Calc_train.ipynb, Calc_test.ipynb, mass_train.ipynb, mass_test.ipynb   # ROI mapping, train/test sets
│   ├── s1-s10_creation.ipynb                                                  # S1 and S10 patch datasets
│   ├── s1_/s10_Resnet_(not)pretrained.py, s10_VGG16_pretrained.py             # Patch classifiers
│   ├── S10_ [...] × n.py                                                       # Whole-image top-layer configurations
│   ├── 1x1_/2x2_/5x5_poolsize.py                                              # Fully connected head variants
│   └── confusion_matrix.py
├── Results/            # Training logs per experiment (patch, whole-image, per-image AUC, FC head)
└── Deep Learning to Improve Breast Cancer Detection on Screening Mammography.pdf   # Project report
```

**Tech stack:** Python, PyTorch, torchvision (ResNet50, VGG16), OpenCV, Pandas, NumPy

**Data:** the CBIS-DDSM dataset is not included in this repository because of its size. It is publicly available from The Cancer Imaging Archive. The notebooks use local paths that need to be adjusted.

---

## Acknowledgments

Many thanks to my supervisor, Jitin Jami, for his guidance and support throughout this project at the MaD Lab, FAU Erlangen-Nürnberg.
