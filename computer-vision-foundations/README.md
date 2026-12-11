# Computer vision foundations

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-red.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-green.svg)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/tests-46%20passed-brightgreen.svg)](code/tests/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Core computer vision systems built from first principles, from classical image processing through residual networks and Vision Transformers to self-supervised learning. Nothing relies on a high-level model library, and every model is checked against a published benchmark.

| Model | Task | Accuracy | Params |
|:--|:--|--:|--:|
| CNN in NumPy | MNIST | 95.90% | ~103K |
| ResNet-18 | CIFAR-10 | 93.43% | 11.2M |
| ViT-Tiny | CIFAR-10 | 86.70% | 5.36M |
| SimCLR | CIFAR-10, linear evaluation | 68.23% | n/a |

![Accuracy of the four models](code/results_summary.png)

Each module below has its own README with the architecture, training set-up and usage.

## Classical computer vision

[`classical_cv/`](code/classical_cv/README.md) implements the foundational image processing algorithms in NumPy and checks each one against OpenCV. It covers Gaussian blur with a configurable σ, Sobel gradients with magnitude and direction, the full five-stage Canny pipeline (smoothing, gradients, non-maximum suppression, double thresholding and hysteresis), and rotation, affine and perspective warps through a 3×3 homography. Every transform uses inverse mapping, so the output has no holes, and the side-by-side comparisons with OpenCV are in `classical_cv/outputs/`.

## CNN from scratch in NumPy

[`cnn_scratch/`](code/cnn_scratch/README.md) builds a full CNN with no deep learning framework. Convolution, pooling, dense layers, ReLU, softmax, cross-entropy and SGD with momentum are all derived and coded by hand, each layer exposes `forward()`, `backward()` and `get_params()`, and He initialisation keeps ReLU gradients from vanishing.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["Input<br/>1×28×28"] --> C1["Conv 1→8<br/>ReLU, MaxPool"]
    C1 --> C2["Conv 8→16<br/>ReLU, MaxPool"]
    C2 --> F["Flatten"]
    F --> D["Dense 784→128, ReLU<br/>Dense 128→10, Softmax"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN io
    class C1,C2 conv
    class F pool
    class D head
```

The network first learns a synthetic line-pattern task (100.00% test accuracy after 10 epochs) and then reaches 95.90% on all 1,000 MNIST test images. [`test_gradcheck.py`](code/tests/test_gradcheck.py) checks every layer's gradient, and the whole network's, against finite differences. [`compare_implementations.py`](code/pytorch_cnn/compare_implementations.py) trains a PyTorch copy of the same architecture on the same data, which reaches 93.00%.

## ResNet-18 in PyTorch

[`pytorch_cnn/`](code/pytorch_cnn/README.md) writes ResNet-18 out by hand after He et al. (2015), with the 3×3 stem suited to 32×32 inputs. It uses no `torchvision.models`, so every `BasicBlock`, projection shortcut and pooling layer is explicit. The best test accuracy is 93.43% at epoch 46 (93.38% at the last epoch, with 99.40% training accuracy), and every epoch is logged in [`training_history.json`](code/pytorch_cnn/training_history.json).

<details>
<summary>Training configuration</summary>

| Parameter | Value |
|:--|:--|
| Optimiser | SGD, momentum 0.9, weight decay 5×10⁻⁴ |
| Learning rate | 0.1, cut tenfold at epochs 20, 35 and 45 |
| Epochs | 50 |
| Augmentation | RandomCrop(32, padding=4), RandomHorizontalFlip |
| Batch size | 128 |

</details>

![ResNet-18 per-class accuracy on CIFAR-10](code/pytorch_cnn/resnet_per_class.png)

## Vision transformer (ViT-Tiny)

[`vision_transformers/`](code/vision_transformers/README.md) follows the DeiT-Tiny configuration (Touvron et al., 2021) with Pre-LN blocks and `F.scaled_dot_product_attention` for Flash Attention. A 32×32 image becomes 64 patch tokens of 4×4 plus a CLS token, passed through 12 layers of width 192 with 3 heads and an MLP ratio of 4.0, for 5.36M parameters in all.

It reaches 86.70% after 100 epochs on a Kaggle T4, 6.7 points below ResNet-18 with 52.1% fewer parameters. That gap matches the literature, since ViT lacks the locality and translation equivariance of a convolution and needs far more data to make up for it. Dosovitskiy et al. (2020) find that ViT overtakes comparable CNNs only after pre-training on datasets much larger than ImageNet-1k, and CIFAR-10 has 50,000 training images. The commonest error is cat against dog (69.5% and 79.6% per-class accuracy), about 19% of all errors, which is a known hard pair at 32×32. The [ViT README](code/vision_transformers/README.md#comparison-with-resnet-18) has the full comparison and the training curves.

<details>
<summary>Training configuration</summary>

| Parameter | Value |
|:--|:--|
| Optimiser | AdamW, with bias, LayerNorm, CLS token and positional embeddings excluded from decay (Loshchilov and Hutter, 2019) |
| Learning rate | 10-epoch linear warm-up, then cosine annealing from a peak of 1×10⁻³ |
| Regularisation | MixUp (α=0.2), CutMix (α=1.0), TrivialAugmentWide, RandomErasing (p=0.25), label smoothing (ε=0.1), gradient clipping at 1.0 |
| Hardware | Kaggle T4, 100 epochs |

</details>

## Self-supervised learning with SimCLR

[`self_supervised_learning/`](code/self_supervised_learning/README.md) implements SimCLR (Chen et al., 2020). The encoder is pretrained with no labels, and a linear classifier on its frozen features then measures how good the representation is. The model is a ResNet-18 encoder with a two-layer MLP projection head (512→512→512, as configured in `train_simclr.py`), trained with NT-Xent loss at τ=0.5 on two random views of each image (RandomResizedCrop, ColorJitter, GaussianBlur, RandomHorizontalFlip, RandomGrayscale).

After 100 pretraining epochs at batch size 256 with Adam and cosine annealing, and 90 epochs of linear evaluation, it reaches 68.23% on CIFAR-10 trained on a CPU. The original paper trains a ResNet-50 at batch size 4096 for 1000 epochs on TPUs and reports far higher accuracy, so this figure reflects a ResNet-18 on a much smaller budget.

## Key findings

ResNet-18 beats ViT-Tiny by 6.7 points on CIFAR-10 (93.43% against 86.70%). The gap measures what the inductive biases of a convolution, locality and translation equivariance, are worth when labelled data is scarce, and its direction agrees with the original ViT paper.

SimCLR's label-free representation supports 68.23% linear accuracy, against 93.43% for the fully supervised ResNet-18. The difference comes from the harder optimisation problem and from probing a non-linear representation with a linear classifier.

Both ResNet-18 and ViT-Tiny fail most often on cat against dog. The two classes are genuinely ambiguous at 32×32, so the confusion comes from the input scale and holds for either architecture.

The finite-difference checks on the NumPy CNN found a real fault. The cross-entropy gradient was being passed through the softmax Jacobian a second time, and the network still trained, so the earlier code reported 90.94% on 960 test images. With the gradient fixed and all 1,000 test images scored, the same network reaches 95.90%.

## Tests and set-up

[`test_core.py`](code/tests/test_core.py) holds 38 unit tests across every module, and [`test_gradcheck.py`](code/tests/test_gradcheck.py) adds 8 finite-difference gradient checks. They all run on a CPU with synthetic data, with no downloads.

```bash
python -m pytest code/tests/ -v   # 46 passed
```

Set up the environment from the repository root as the [main README](../README.md) describes, which needs Python 3.12. Then, from this folder:

```bash
python code/pytorch_cnn/train_cifar.py                     # ResNet-18 on CIFAR-10
python code/self_supervised_learning/train_simclr.py       # SimCLR pretraining
python code/self_supervised_learning/linear_eval.py        # SimCLR linear evaluation
```

ViT-Tiny trains best on a GPU, so open `code/vision_transformers/vit-cifar10-kaggle.ipynb` on a Kaggle T4.

<details>
<summary>Test classes</summary>

```
38 tests across 15 test classes
├── TestCorrelated2d          (3 tests)    shape, multichannel, identity kernel
├── TestGaussianKernel        (3 tests)    shape, normalisation, symmetry
├── TestGaussianBlur          (2 tests)    spatial dims, finite output
├── TestSobelEdges            (3 tests)    return structure, non-negativity, flat image
├── TestCannyEdgeDetector     (3 tests)    shape, binary output, flat image
├── TestNonMaxSuppression     (1 test)     output shape
├── TestDoubleThreshold       (2 tests)    shape, strong > weak threshold invariant
├── TestResNet18              (4 tests)    output shape, finite, skip connections, batch invariance
├── TestResNet18Channels      (1 test)     custom in_channels
├── TestPatchEmbedding        (2 tests)    output shape with CLS token, patch size variants
├── TestVitTiny               (3 tests)    output shape, finite, batch invariance
├── TestNTXentLoss            (3 tests)    scalar output, finite, temperature effect
├── TestProjectionHead        (2 tests)    output shape, custom dims
├── TestSimCLRModel           (3 tests)    projected/encoder output shapes, finite
└── TestSimCLRAugmentation    (3 tests)    returns two tensors, correct shape, views differ
```

</details>

<details>
<summary>Folder structure</summary>

```
computer-vision-foundations/
├── code/
│   ├── classical_cv/               # NumPy-only edge detection and geometric transforms
│   ├── cnn_scratch/                # CNN built from scratch: forward pass, backprop, SGD
│   ├── pytorch_cnn/                # ResNet-18 from scratch in PyTorch
│   ├── vision_transformers/        # ViT-Tiny from scratch in PyTorch
│   ├── self_supervised_learning/   # SimCLR contrastive learning pipeline
│   └── tests/
│       ├── test_core.py            # 38 unit tests covering all modules
│       └── test_gradcheck.py       # 8 finite-difference gradient checks of the NumPy CNN
└── README.md
```

</details>

## References

- He, K. et al. (2015). *Deep Residual Learning for Image Recognition.* [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words.* [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron, H. et al. (2021). *Training data-efficient image transformers & distillation through attention.* [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
- Chen, T. et al. (2020). *A Simple Framework for Contrastive Learning of Visual Representations.* [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- Canny, J. (1986). *A Computational Approach to Edge Detection.* IEEE TPAMI, 8(6), 679-698.
- Loshchilov, I. & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)

Part of the [applied-ml portfolio](../README.md).
