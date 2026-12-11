# CNN from scratch in NumPy

A convolutional network written in NumPy alone, with the forward pass, backpropagation through every layer type and SGD with momentum all coded by hand. It reaches 95.90% test accuracy on MNIST after 5 epochs on 5,000 training images, scored on 1,000 test images, and every gradient it computes is checked against finite differences.

![Training curves](mnist_training.png)

> [!NOTE]
> Corrected in November 2026. Earlier versions passed the cross-entropy gradient through the softmax Jacobian a second time, scored only 960 of the 1,000 test images and reported 90.94%. Both faults are fixed, every figure on this page comes from the corrected code, and the gradient checks below fail if the doubled Jacobian returns.

## Results

| metric | value |
|:--|--:|
| test accuracy | 95.90% |
| train accuracy, final epoch | 97.06% |
| test loss | 0.1428 |

The run uses 5,000 training and 1,000 test images, 5 epochs and seed 42. Every figure here is read from [`results.json`](results.json), which `test_real_mnist.py` writes at the end of each run.

Train loss falls from 0.82 to 0.10 over the 5 epochs, lower at every epoch, and at the final epoch train accuracy is 1.2 points above test. Test loss starts below train loss because train loss is averaged over every mini-batch in the epoch, early ones included, while test loss is measured once on the weights at the end of the epoch.

The network gets 41 of the 1,000 test images wrong. Digit 1 is perfect at 100.00% and 8 is weakest at 86.52%, and the most frequent confusions are 8 read as 9 (3), 8 read as 0 (3) and 2 read as 8 (3), from the confusion matrix in `results.json`.

![Misclassified examples](mistakes.png)

<details>
<summary>Per-class accuracy</summary>

| digit | accuracy | most frequent wrong prediction (count) |
|:--|--:|:--|
| 0 | 98.82% | 6 (1) |
| 1 | 100.00% | none |
| 2 | 89.66% | 8 (3) |
| 3 | 98.13% | 8 (1) |
| 4 | 98.18% | 9 (1) |
| 5 | 96.55% | 9 (1) |
| 6 | 97.70% | 0 (2) |
| 7 | 94.95% | 9 (2) |
| 8 | 86.52% | 9 (3) |
| 9 | 97.87% | 7 (1) |

</details>

## Gradient checks

[`test_gradcheck.py`](../tests/test_gradcheck.py) compares each analytical gradient with a central-difference estimate in float64, with a step of 1e-6, and fails when the relative error reaches 1e-6. It runs with the foundations test suite, 8 checks in all.

| check | differentiated with respect to |
|:--|:--|
| `Conv2D`, padding 1 and stride 1, then padding 0 and stride 2 | input, weights and bias |
| `MaxPool2D` | input |
| `Dense` | input, weights and bias |
| `ReLU`, `Softmax` | input |
| softmax followed by cross-entropy | logits, which must equal (p − y) / batch |
| conv, ReLU, pool, dense and softmax under cross-entropy | every parameter of the network |

## Check against PyTorch

[`compare_implementations.py`](../pytorch_cnn/compare_implementations.py) trains the same architecture in PyTorch on the same data and writes [`comparison_results.json`](../pytorch_cnn/comparison_results.json).

| metric | NumPy | PyTorch |
|:--|--:|--:|
| train accuracy | 97.06% | 93.64% |
| test accuracy | 95.90% | 93.00% |
| train loss | 0.1041 | 0.2122 |
| test loss | 0.1428 | 0.2101 |

The gaps are 3.42 and 2.90 points in accuracy and 0.1082 and 0.0674 in loss. The two frameworks draw initial weights from different random number generators, so this compares two training runs of one architecture, and the gradient checks are the exact test. The NumPy side reproduces the headline run exactly, since both use seed 42.

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart TD
    IN["Input<br/>(batch, 1, 28, 28)"] --> C1["Conv2D(1→8, 3×3, pad=1)<br/>ReLU<br/>MaxPool2D(2×2)"]
    C1 -- "(batch, 8, 14, 14)" --> C2["Conv2D(8→16, 3×3, pad=1)<br/>ReLU<br/>MaxPool2D(2×2)"]
    C2 -- "(batch, 16, 7, 7)" --> F["Flatten"]
    F -- "(batch, 784)" --> D["Dense(784 → 128)<br/>ReLU<br/>Dense(128 → 10)<br/>Softmax"]
    D --> OUT["(batch, 10) class probabilities"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN,OUT io
    class C1,C2 conv
    class F pool
    class D head
```

The network has about 103,000 parameters, most of them in the dense layers.

## Implementation

Each layer in `layers.py` implements three methods. `forward(input)` computes the output and caches the input, `backward(grad_output)` applies the chain rule and returns the gradient for the previous layer, and `get_params()` hands `(parameter, gradient)` pairs to the optimiser.

`CrossEntropyLoss.backward()` in `network.py` returns the gradient with respect to the probabilities, −y / p / batch. The `Softmax` layer's backward pass turns that into (p − y) / batch for the logits, so the Jacobian is applied exactly once.

Weights use He initialisation, `std = sqrt(2 / fan_in)`, which keeps gradient variance stable through ReLU layers. The optimiser in `train.py` is SGD with momentum 0.9. Training drops the last partial batch of each shuffled epoch, and evaluation scores every test image.

<details>
<summary>Layer by layer</summary>

| layer | forward | backward |
|:--|:--|:--|
| `Conv2D` | sliding-window convolution | ∂L/∂W from input patches, ∂L/∂x from transposed weights |
| `MaxPool2D` | max over 2×2 windows | whole gradient to the max position, zero elsewhere |
| `Dense` | xW + b | ∂L/∂W = xᵀ @ grad, ∂L/∂x = grad @ Wᵀ |
| `ReLU` | max(0, x) | grad × (input > 0) |
| `Softmax` | eˣ / Σeˣ | full Jacobian |
| `Flatten` | reshape to 1D | reshape to the original dimensions |

```python
# Dense layer backward
def backward(self, grad_output: np.ndarray) -> np.ndarray:
    self.grad_weights = self.input.T @ grad_output    # ∂L/∂W
    self.grad_bias    = grad_output.sum(axis=0)       # ∂L/∂b
    return grad_output @ self.weights.T               # ∂L/∂x, passed to the previous layer
```

</details>

## Validation order

Before MNIST, the network is trained on a synthetic task with an obvious answer, 600 training and 150 test images of 14×14 pixels in three classes (vertical, horizontal and diagonal lines). `test_mnist.py` reaches 100.00% test accuracy from the first epoch and 100.00% train accuracy from the second.

<details>
<summary>Synthetic run log</summary>

```
Epoch  1: Train  72.74%, Test 100.00%
Epoch  2: Train 100.00%, Test 100.00%
Epoch  3: Train 100.00%, Test 100.00%
Epoch  4: Train 100.00%, Test 100.00%
Epoch  5: Train 100.00%, Test 100.00%
Epoch  6: Train 100.00%, Test 100.00%
Epoch  7: Train 100.00%, Test 100.00%
Epoch  8: Train 100.00%, Test 100.00%
Epoch  9: Train 100.00%, Test 100.00%
Epoch 10: Train 100.00%, Test 100.00%
```

</details>

## Usage

Setup is in the root README, and TensorFlow is used only to download MNIST.

<details>
<summary>Commands, run log and files</summary>

```bash
python test_mnist.py        # synthetic line patterns
python test_real_mnist.py   # MNIST training and evaluation, writes results.json
python -m pytest ../tests/test_gradcheck.py -v
```

```
Epoch 1/5 - Train Loss: 0.8175, Train Acc: 0.7344, Test Loss: 0.3811, Test Acc: 0.8750
Epoch 2/5 - Train Loss: 0.2456, Train Acc: 0.9261, Test Loss: 0.2043, Test Acc: 0.9340
Epoch 3/5 - Train Loss: 0.1668, Train Acc: 0.9497, Test Loss: 0.1585, Test Acc: 0.9500
Epoch 4/5 - Train Loss: 0.1160, Train Acc: 0.9655, Test Loss: 0.1793, Test Acc: 0.9420
Epoch 5/5 - Train Loss: 0.1041, Train Acc: 0.9706, Test Loss: 0.1428, Test Acc: 0.9590
```

| file | contents |
|:--|:--|
| `layers.py` | every layer with its forward and backward pass |
| `network.py` | `Network` class and `CrossEntropyLoss` |
| `train.py` | SGD with momentum, the training loop and evaluation |
| `test_mnist.py` | synthetic pattern validation |
| `test_real_mnist.py` | MNIST training and evaluation |
| `results.json` | history, per-class accuracy and confusion matrix of the reported run |
| `cnn_scratch_test.py` | unit tests for the training loop |
| [`../tests/test_gradcheck.py`](../tests/test_gradcheck.py) | finite-difference gradient checks |

</details>

## References

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors.* Nature, 323(6088), 533-536.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* ICCV 2015, pp. 1026-1034. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE, 86(11), 2278-2324.

Part of the [applied-ml portfolio](../../../README.md).
