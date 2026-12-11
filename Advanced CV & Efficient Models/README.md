# Advanced CV and efficient models

PyTorch implementations of efficient architectures and model compression, written from scratch and benchmarked on CIFAR-10. Every compression experiment starts from the ResNet-18 trained in `computer-vision-foundations` (93.43% top-1, 11.17M parameters).

| Area | Directory | What it covers |
|:--|:--|:--|
| Efficient architectures | [`code/efficient_architectures/`](code/efficient_architectures/) | EfficientNet, ConvNeXt, receptive fields |
| Compression | [`code/compression/`](code/compression/) | Distillation, PTQ, pruning, latency |
| Detection | [`code/detection/`](code/detection/) | YOLOv8n on PCB defects, NumPy metrics |
| Segmentation | [`code/segmentation/`](code/segmentation/) | U-Net, combined BCE and Dice loss |

Set up the environment from the repository root as the [main README](../README.md) describes. Every script finds its data under `<repo_root>/data/` through `Path(__file__).resolve().parents[N] / "data"`, so no path needs configuring.

## Results at a glance

| Module | Model | Result |
|:--|:--|--:|
| Architectures | ConvNeXt-Tiny, linear probe | 95.08% |
| Architectures | EfficientNet-B0, linear probe | 90.06% |
| Architectures | ResNet-18, linear probe | 83.83% |
| Architectures | ViT-Tiny, linear probe | 80.72% |
| Compression | Static INT8 PTQ | 93.44% |
| Compression | 40% L1 pruning | 93.27% |
| Compression | SmallCNN, distilled | 78.33% |
| Detection | YOLOv8n, mAP@0.5 | 0.9896 |
| Segmentation | U-Net, Dice on 508 Carvana validation images | 0.9955 |

The full benchmark numbers are in [`experiments/results.md`](experiments/results.md).

## Efficient architectures

EfficientNet (Tan and Le, ICML 2019) stacks Mobile Inverted Bottleneck blocks with Squeeze-Excitation attention and scales width, depth and resolution together from one coefficient. The B0, B1 and B4 variants are in [`efficientnet.py`](code/efficient_architectures/efficientnet.py).

ConvNeXt (Liu et al., CVPR 2022) modernises a ResNet recipe with 7x7 depthwise convolutions in place of 3x3, Layer Normalisation in place of BatchNorm and GELU in place of ReLU, and it adds inverted-bottleneck MLP blocks and a learnable layer scale. The Tiny, Small and Base variants are in [`convnext.py`](code/efficient_architectures/convnext.py).

### Linear probe benchmark

Each ImageNet-pretrained backbone (from timm) is frozen, its L2-normalised features feed a logistic regression (C=0.316), and inference time is the single-image CPU median over 200 runs.

| Architecture | Top-1 | Params | Top-1 per M params |
|:--|--:|--:|--:|
| ConvNeXt-Tiny | 95.08% | 27.8M | 3.42 |
| EfficientNet-B0 | 90.06% | 4.0M | 22.52 |
| ResNet-18 | 83.83% | 11.2M | 7.49 |
| ViT-Tiny | 80.72% | 5.5M | 14.68 |

EfficientNet-B0 gives the most accuracy per parameter (counting backbone parameters with `num_classes=0`), which fits the compound scaling hypothesis, while ConvNeXt-Tiny leads on absolute accuracy. ViT-Tiny scores lowest because a frozen linear probe at this scale widens the gap between transformer and ConvNet features, and self-attention cannot make full use of its long-range capacity. The benchmark script is [`benchmark_architecture.py`](experiments/benchmark_architecture.py).

<details>
<summary>Inference example</summary>

```python
# code/efficient_architectures/convnext.py
import torch
from convnext import convnext_tiny

model = convnext_tiny(num_classes=1000)
model.eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    logits = model(x)        # shape: (1, 1000)
pred = logits.argmax(dim=1)
```

</details>

## Model compression

All three techniques start from the same ResNet-18 checkpoint. Latency is the single-sample CPU median over 100 runs, and the [compression README](code/compression/README.md) has the full set-up.

| Method | Params | Size | Latency | Top-1 |
|:--|--:|--:|--:|--:|
| ResNet-18, FP32 baseline | 11.17M | 42.70 MB | 9.47 ms | 93.43% |
| Static INT8 (PTQ) | 11.17M | 10.80 MB | 6.21 ms | 93.44% |
| Dynamic INT8 | 11.17M | 42.69 MB | 18.80 ms | 93.44% |
| 40% L1 unstructured pruning | 11.17M | 42.70 MB | 9.47 ms | 93.27% |
| SmallCNN, distilled (T=4, a=0.3) | 0.17M | 0.65 MB | 0.86 ms | 78.33% |
| SmallCNN, CE baseline | 0.17M | 0.65 MB | 0.84 ms | 78.97% |

Static INT8 quantisation shrinks the model 3.95x and runs 1.52x faster with no loss of accuracy. Distillation cuts parameters 65.6x and latency 14.4x at a cost of 15.10 points against the teacher, and the student trained on labels alone does 0.64 points better, so at this compression ratio distillation adds nothing. Pruning 40% of weights costs 0.16 points after fine-tuning and gives no CPU speedup, because dense kernels process zeroed weights exactly like any others.

<details>
<summary>Inference example</summary>

```python
# code/compression/distillation.py
import torch
from distillation import build_student

model = build_student(num_classes=10)
ckpt = torch.load(
    "checkpoints/distillation/best_student_distill.pth", map_location="cpu"
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
x = torch.randn(1, 3, 32, 32)
with torch.no_grad():
    logits = model(x)        # shape: (1, 10)
pred = logits.argmax(dim=1)
```

</details>

## Object detection

YOLOv8n is fine-tuned on 8,001 PCB images in six defect classes (mouse_bite, spur, missing_hole, short, open_circuit, spurious_copper), split 80/10/10 with seed 42. The detection metrics (IoU, NMS, 11-point AP, mAP) are reimplemented in NumPy in [`metrics.py`](code/detection/metrics.py), separately from the Ultralytics pipeline.

| Test set, 801 images, 1,621 instances | |
|:--|--:|
| mAP@0.5 | 0.9896 |
| mAP@0.5:0.95 | 0.6025 |
| Precision | 0.9769 |
| Recall | 0.9837 |

The model has 3.0M parameters, 8.1 GFLOPs and 6.0 MB on disk, and it runs at 3.9 ms per image on a Tesla T4. The 0.39 gap between the two mAP figures comes from tight box localisation on small defects, which span roughly 3-7% of the image width, and most errors are false positives on background texture with little confusion between classes. The [error analysis](code/detection/yolov8_pcb.md) has per-class AP, the confusion matrix and PR curves, and training runs in [`yolov8_pcb_kaggle.ipynb`](code/detection/yolov8_pcb_kaggle.ipynb).

<details>
<summary>Inference example</summary>

```python
# code/detection/
from ultralytics import YOLO

model = YOLO("best_pcb_yolov8n.pt")
results = model.predict("image.jpg", conf=0.487, imgsz=640)
for r in results:
    print(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)
```

</details>

## Semantic segmentation

U-Net (Ronneberger et al., MICCAI 2015) is a symmetric encoder-decoder joined by concatenated skip connections. The encoder widens from 1 or 3 input channels through 64, 128, 256 and 512 to 1024, and the decoder mirrors it back down to the class count. Every convolution uses `padding=1`, so the mask keeps the input's spatial size. Training minimises `alpha * BCE + (1 - alpha) * Dice` with `alpha=0.3`. The code is in [`unet.py`](code/segmentation/unet.py) and [`segmentation_loss.py`](code/segmentation/segmentation_loss.py).

### Carvana image masking (Kaggle, 2017)

Car silhouettes are segmented from 512x512 RGB images in the Carvana Image Masking Challenge data, with a 90/10 train and validation split at seed 42. The [evaluation](code/segmentation/outputs/evaluation_results.csv) of 508 validation images gives a mean Dice of 0.9955 and a mean IoU of 0.9932. Dice climbs from 0.70 at epoch 1 to 0.95 by epoch 5 and sits near 0.99 from epoch 10, and the training and validation losses stay close throughout with no sign of overfitting. Training runs in [`train_unet_carvana.ipynb`](code/segmentation/train_unet_carvana.ipynb), and the checkpoint is `code/segmentation/outputs/checkpoints/best_unet_carvana.pth`.

<details>
<summary>Training configuration</summary>

| Parameter | Value |
|:--|:--|
| Input size | 512 x 512, RGB |
| Batch size | 8 |
| Epochs | 20 |
| Optimiser | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | OneCycleLR (max_lr=1e-4) |
| Loss | 0.3 * BCE + 0.7 * Dice |
| AMP | fp16 (GradScaler) |
| Gradient clipping | max_norm=1.0 |
| Hardware | Kaggle T4 |
| Seed | 42 |

</details>

### LGG MRI brain tumour segmentation

Lower-grade glioma regions are segmented from greyscale MRI slices in the LGG MRI Segmentation data (Buda et al., Computers in Biology and Medicine, 2019). Each patient has a directory (TCGA_* prefix) of paired `<slice>.tif` and `<slice>_mask.tif` files, and the split is by patient (`val_fraction=0.1`) so that no anatomy leaks between training and validation. A trained checkpoint exists at `code/segmentation/checkpoints/best_unet_lgg.pth`, but its final validation Dice and loss cannot be recovered without loading it. The training script is [`train_unet.py`](code/segmentation/train_unet.py).

<details>
<summary>Training configuration</summary>

| Parameter | Value |
|:--|:--|
| Input size | 256 x 256, greyscale |
| Batch size | 4 |
| Epochs | 20 |
| Optimiser | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss | 0.3 * BCE + 0.7 * Dice |
| Augmentation | Random horizontal flip, rotation +-10 degrees |
| Gradient clipping | max_norm=1.0 |
| Seed | 42 |

</details>

<details>
<summary>Inference example</summary>

```python
# code/segmentation/unet.py
import torch
from unet import UNet

model = UNet(in_channels=3, num_classes=1)
ckpt = torch.load(
    "outputs/checkpoints/best_unet_carvana.pth", map_location="cpu"
)
model.load_state_dict(ckpt["model"])
model.eval()
x = torch.randn(1, 3, 512, 512)
with torch.no_grad():
    mask = torch.sigmoid(model(x)) > 0.5   # shape: (1, 1, 512, 512)
```

</details>

## Reproducing the results

Run these from the repository root. The environment needs Python 3.12, PyTorch, timm, scikit-learn and ultralytics.

```bash
# Architecture linear probe benchmark
python "Advanced CV & Efficient Models/experiments/benchmark_architecture.py"

# Post-training quantisation
python "Advanced CV & Efficient Models/code/compression/quantization.py"

# Inference benchmark, teacher against student
python "Advanced CV & Efficient Models/code/compression/inference_benchmark.py"

# LGG segmentation training
python "Advanced CV & Efficient Models/code/segmentation/train_unet.py"
```

Distillation (about 25 minutes) and unstructured pruning run best on a Kaggle T4. Run `code/compression/distillation-kaggle.ipynb` or `code/compression/pruning_kaggle.ipynb` there with the `resnet_input` dataset attached.

<details>
<summary>Code structure</summary>

```
Advanced CV & Efficient Models/
|-- code/
|   |-- efficient_architectures/
|   |   |-- efficientnet.py              # EfficientNet-B0/B1/B4 from scratch
|   |   |-- convnext.py                  # ConvNeXt-Tiny/Small/Base from scratch
|   |   `-- receptive_field_analysis.py  # Theoretical and empirical RF analysis
|   |-- compression/
|   |   |-- distillation.py              # SmallCNN, distillation_loss, build_student
|   |   |-- train_distillation.py        # Distillation and CE baseline training
|   |   |-- quantization.py              # Dynamic and static INT8 PTQ
|   |   |-- inference_benchmark.py       # Teacher vs student latency benchmark
|   |   `-- visualize_soft_targets.py    # Soft target distributions at T=1,2,4,8
|   |-- detection/
|   |   |-- metrics.py                   # IoU, NMS, AP, mAP (NumPy, from scratch)
|   |   |-- test_metrics.py              # Pytest suite for metrics
|   |   `-- yolov8_pcb_kaggle.ipynb      # YOLOv8n PCB defect detection
|   `-- segmentation/
|       |-- unet.py                      # U-Net encoder-decoder from scratch
|       |-- segmentation_loss.py         # Dice loss, IoU score, combined BCE+Dice
|       |-- train_unet.py                # LGG MRI training script
|       `-- train_unet_carvana.ipynb     # Carvana training notebook
`-- experiments/
    `-- benchmark_architecture.py        # Linear probe benchmark via timm
```

</details>

## References

- Hinton, G., Vinyals, O., and Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Han, S., Pool, J., Tran, J., and Dally, W. (2015). Learning both Weights and Connections for Efficient Neural Networks. NeurIPS 2015.
- Jacob, B. et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018.
- Nagel, M. et al. (2021). A White Paper on Neural Network Quantization. arXiv:2106.08295.
- Tan, M. and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019.
- Liu, Z. et al. (2022). A ConvNet for the 2020s. CVPR 2022.
- Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
