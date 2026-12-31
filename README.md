# Helmet Detection with CNNs and Transfer Learning

An image classifier that separates workers with and without safety helmets. A frozen VGG-16 with a small classification head labels all 95 test images correctly. **The dataset makes this easier than it sounds:** see [Why 100% is misleading](#why-100-is-misleading).

> **Context:** Computer vision project of my AI/ML programme, for a simulated company, SafeGuard Corp. The data has 631 colour images at 200 × 200 pixels: 311 with a helmet and 320 without.

---

## What I built

Split 70/15/15: 441 training, 95 validation and 95 test images. Every model was trained for 10 epochs.

| Model | Train accuracy | Validation accuracy | Test accuracy |
|---|---|---|---|
| 1. CNN from scratch (3 convolutional layers) | 0.998 | 0.989 | not tested |
| 2. VGG-16, frozen, with one output layer | 1.000 | 1.000 | not tested |
| 3. VGG-16 with a 128 → 64 dense head and 0.3 dropout | 1.000 | 1.000 | not tested |
| **4. Model 3 with data augmentation (selected)** | **1.000** | **1.000** | **1.000** |

Augmentation used rotation up to 20°, and shifts, shear and zoom up to 10%.

---

## Why 100% is misleading

"With helmet" pictures are mostly whole work scenes, while "without helmet" pictures are close-up faces. (In a random sample of 70 images from each class, all 70 without a helmet were close-ups.) A model can separate the two by framing alone, without looking for a helmet.

- A simple CNN trained from scratch already reaches 98.9%, which suggests the task is easy.
- Transfer learning, the larger head and augmentation cannot be ranked, because all three are perfect on validation.
- With 95 test images, a perfect score is still consistent with a true error rate of up to about 3%.

A camera on a real site would show workers without helmets in full scenes. The sample contained none, so real-world performance is unknown.

---

## Technical choices (and why)

- **Transfer learning,** because 441 training images are too few to learn good visual features from scratch.
- **Frozen VGG-16 layers,** so only the small head is trained.
- **Colour images.** I tried a greyscale conversion during exploration but trained on RGB.
- **A held-out test set** used only for the selected model.

---

## Next steps

1. Collect full-scene images of workers without helmets, or crop every image to the head before classifying.
2. Check what the model looks at, for example with Grad-CAM.
3. Test on images from a different source.

My follow-up, [Helmet-Detection-Advanced-CV](https://github.com/ADESHINAAJ/Helmet-Detection-Advanced-CV), detects the person first and then classifies the crop.

---

## Repository structure

```
Helmet-Detection-CNN/
├── README.md
├── HelmNet.ipynb
├── data/                  # images (images_proj.npy) and labels
└── requirements.txt
```
