# U-Net segmentation from scratch

A U-Net built from `nn.Module` primitives and trained on two datasets, Carvana (RGB car masks) and LGG MRI (single-channel brain tumour masks). Carvana has a recorded evaluation. The LGG run trains and saves checkpoints but has no recorded metric, so no figure is quoted for it.

| Carvana, 508 validation images | Mean | Min | Max |
|:--|--:|--:|--:|
| Dice | 0.9955 | 0.9868 | 0.9973 |
| IoU | 0.9932 | 0.9764 | 0.9967 |

The per-image values are in [`evaluation_results.csv`](outputs/evaluation_results.csv), and their distribution is in [`metrics_histogram.png`](outputs/metrics_histogram.png).

![Four Carvana examples: input image, ground-truth mask and predicted mask](outputs/predictions.png)

![Combined BCE and Dice loss for training and validation, and validation Dice score, over 20 epochs](outputs/training_curves.png)

<details>
<summary>Training configuration</summary>

| Dataset | Input | Configuration |
|:--|:--|:--|
| Carvana Image Masking | 512 x 512, 3 channels | 20 epochs, batch size 8, learning rate 1e-4, AdamW, OneCycleLR, mixed precision, 10% validation split, seed 42 |
| LGG MRI | 256 x 256, 1 channel | 20 epochs, batch size 4, learning rate 1e-4, ReduceLROnPlateau, patient-level 90/10 split, seed 42 |

The LGG split is drawn over patients, so all of a patient's slices sit in either training or validation, and no anatomy leaks between them.

</details>

## Implementation

[`unet.py`](unet.py) defines `DoubleConv`, `Down`, `Up` and `UNet`. Each `DoubleConv` applies two 3x3 convolutions with batch normalisation and ReLU, and same-padding keeps the output at the input's spatial size, where the original paper used unpadded convolutions and cropped the skip connections. `Up` supports both bilinear upsampling and transposed convolution. Training minimises 0.3 × binary cross-entropy + 0.7 × Dice loss (`alpha=0.3` weights the BCE term), with `dice_loss` in [`segmentation_loss.py`](segmentation_loss.py).

[`test_unet.py`](test_unet.py) holds 16 unit tests covering shape preservation, odd-sized and non-square inputs, a batch of one, output dtype and gradient flow.

```bash
python -m pytest "Advanced CV & Efficient Models/code/segmentation/" -v
```

<details>
<summary>Files</summary>

| File | Contents |
|:--|:--|
| `unet.py` | U-Net building blocks and the full model |
| `segmentation_loss.py` | Dice loss for the combined objective |
| `train_unet.py` | Training script for the LGG MRI run |
| `train_unet_carvana.ipynb` | Carvana training notebook (Kaggle) |
| `evaluate_unet_carvana.ipynb` | Carvana evaluation notebook |
| `test_unet.py` | 16 unit tests |
| `outputs/` | Evaluation results, prediction grids, metric histogram and training curves |

</details>

The architecture follows Ronneberger, Fischer and Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015 ([arXiv:1505.04597](https://arxiv.org/abs/1505.04597)).
