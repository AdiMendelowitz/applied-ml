# ResNet-18 from scratch in PyTorch

ResNet-18 written from `nn.Module` primitives and trained from scratch on CIFAR-10, reaching 93.43% test accuracy in 50 epochs. The folder also holds a small CNN for MNIST that mirrors the NumPy network in [`cnn_scratch/`](../cnn_scratch/README.md).

![Training and test curves for ResNet-18 on CIFAR-10](resnet_cifar10_training.png)

## Results

| metric | value |
|:--|--:|
| best test accuracy (epoch 46) | 93.43% |
| test accuracy, final epoch | 93.38% |
| training accuracy, final epoch | 99.40% |
| test accuracy after epoch 1 | 35.93% |

The model has 11,173,962 trainable parameters (`resnet.py`) and trained for 50 epochs in `03_resnet_training.ipynb`. The accuracies come from `training_history.json`. The gap between training and test accuracy at the final epoch is 6.0 points, and test accuracy moves by 0.05 points between the best epoch and the last, so the reported figure does not rest on a lucky checkpoint.

| per-class accuracy | sample predictions |
|:--:|:--:|
| ![Per-class accuracy](resnet_per_class.png) | ![Sample predictions](resnet_predictions.png) |

## Architecture

`resnet.py` implements [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (He et al., 2016) without any `torchvision.models` code.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["Input<br/>32×32×3"] --> S["Conv 3×3, stride 1<br/>no MaxPool"]
    S --> L1["BasicBlock ×2<br/>64 channels"]
    L1 --> L2["BasicBlock ×2<br/>128 channels"]
    L2 --> L3["BasicBlock ×2<br/>256 channels"]
    L3 --> L4["BasicBlock ×2<br/>512 channels"]
    L4 --> P["GlobalAvgPool"]
    P --> FC["FC(512→10)"]
    FC --> OUT["Output"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN,OUT io
    class S,L1,L2,L3,L4 conv
    class P pool
    class FC head
```

> [!NOTE]
> The stem is adapted for CIFAR-10. The first convolution is 3×3 with stride 1 and no max-pool, in place of the 7×7 stride-2 convolution and max-pool used for 224×224 ImageNet inputs, which keeps spatial resolution on 32×32 images.

Each `BasicBlock` computes `out = F(x) + x`, where `F` is Conv → BatchNorm → ReLU → Conv → BatchNorm. The shortcut is the identity when shapes match and a 1×1 convolution when the channel count or stride changes. The identity path is what lets the gradient reach early layers, since even when `∂F/∂x` is close to zero the second term below carries the gradient through unchanged.

```
∂L/∂x = ∂L/∂y × (∂F/∂x + 1)
      = ∂L/∂y × ∂F/∂x + ∂L/∂y
```

`cnn_pytotch.py` holds a two-convolution network for MNIST with about 100K parameters, built to match the NumPy CNN layer for layer. `compare_implementations.py` trains it and the NumPy network on the same data and prints the differences in accuracy and loss.

<details>
<summary>Basic CNN diagram</summary>

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["Input<br/>28×28×1"] --> C1["Conv2d(1→8, 3×3)<br/>ReLU<br/>MaxPool(2×2)"]
    C1 --> C2["Conv2d(8→16, 3×3)<br/>ReLU<br/>MaxPool(2×2)"]
    C2 --> F["Flatten"]
    F --> D["Linear(784→128)<br/>ReLU<br/>Linear(128→10)"]
    D --> OUT["Output"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN,OUT io
    class C1,C2 conv
    class F pool
    class D head
```

</details>

## Training configuration

The 93.43% run is the notebook `03_resnet_training.ipynb`. It uses SGD with momentum 0.9 and weight decay 5e-4, batch size 128 and 50 epochs, with random crop (32, padding 4) and random horizontal flip. The learning rate starts at 0.1 and is multiplied by 0.1 at epochs 20, 35 and 45 (`MultiStepLR`), and the rate logged in `training_history.json` follows this schedule to 0.0001.

## Usage

Setup is in the root README. `python resnet.py` and `python cnn_pytotch.py` run shape and parameter checks for the two models. `python train_cifar.py` is a short CPU run that defaults to 10 epochs with the learning rate reduced at epochs 5 and 8, and the full 50-epoch run is in `03_resnet_training.ipynb`. Unit tests for ResNet-18 live in [`../tests/test_core.py`](../tests/test_core.py).

<details>
<summary>Files</summary>

| file | contents |
|:--|:--|
| `resnet.py` | `BasicBlock`, `_make_layer` and the `resnet18` factory |
| `cnn_pytotch.py` | basic CNN for MNIST and its training function |
| `train_cifar.py` | CIFAR-10 training script with a `CONFIG` dict |
| `compare_implementations.py` | NumPy CNN against the PyTorch CNN on the same data |
| `03_resnet_training.ipynb` | the 50-epoch training run and its plots |
| `training_history.json` | loss, accuracy and learning rate for every epoch |

</details>

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016, pp. 770-778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML 2015, pp. 448-456. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)

Part of the [applied-ml portfolio](../../../README.md).
