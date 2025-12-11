#  Brain Tumor Classification Project

## Overview
Project for CS-4641 for brain tumor classification using ML techniques.

## Directory Structure

```
ML-Project/
├─ archive/
│  ├─ Training/
│  │  ├─ glioma/            # Training images for glioma class
│  │  ├─ meningioma/        # Training images for meningioma class
│  │  ├─ pituitary/         # Training images for pituitary class
│  │  └─ notumor/           # Training images for no-tumor class
│  ├─ Testing/
│  │  ├─ glioma/            # Test images for glioma class
│  │  ├─ meningioma/        # Test images for meningioma class
│  │  ├─ pituitary/         # Test images for pituitary class
│  │  └─ notumor/           # Test images for no-tumor class
├─ code/
│  ├─ braintumor.ipynb      # Main notebook: training, evaluation, explanations
│  ├─ Data Cleaning.ipynb   # data preprocessing / cleaning steps
│  ├─ best_model.pth        # Saved weights (base model)
│  ├─ best_model_optimized.pth  # Saved weights (optimized model variant)
│  └─ src/
│     ├─ image_loader.py    # Dataloaders & transforms for training/testing sets
│     ├─ model.py           # Model definitions (TumorNet and TumorNetOptimized)
│     ├─ runner.py          # Training loop helper (runs epochs, logs metrics)
├─ index.html               # git pages for report
├─ style.css                # Styling for index.html
└─ README.md                # Project documentation
```

## Key Files Explained

### `archive/Training` and `archive/Testing`
The dataset of images split between training and testing

### `code/braintumor.ipynb`
Primary notebook to:
- Instantiate and train `TumorNet` (base) and `TumorNetOptimized`.
- Evaluate model (confusion matrix, accuracy, F1). 

### `code/Data Cleaning.ipynb`
Notebook intended for exploring and cleaning raw dataset images (e.g., removing corrupt files, resizing, normalization experiments). May be extended as needed.

### `code/src/image_loader.py`
Contains dataset loading logic. Typical responsibilities:
- Building PyTorch `DataLoader` objects for training and testing sets.
- Applying transforms/augmentations (resize, normalization, flips, etc.).

### `code/src/model.py`
Defines:
- `TumorNet`: base model using EfficientNet-B0 features + simple classifier head.
- `TumorNetOptimized`: optimized variant with projection layer, BatchNorm, ReLU, Dropout, and label smoothing

### `code/src/runner.py`
Training loop utilities. Usually handles:
- Epoch iteration, forward/backward pass.
- Loss computation via model's `compute_loss`.
- Metrics logging / checkpoint saving.

