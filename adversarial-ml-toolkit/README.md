# Adversarial ML toolkit

PyTorch implementations of FGSM, PGD and Carlini-Wagner attacks and of PGD adversarial training, with a tested evaluation pipeline for CIFAR-10 image classifiers.

A ResNet-18 that scores 93.4% on clean CIFAR-10 falls to 35.9% under FGSM noise of 2/255 per pixel, which the eye cannot see, and to 12.0% at 16/255. In the grid below ten test images are attacked at four budgets; green predictions survive and red ones flip.

![FGSM examples across epsilon](experiments/results/fgsm_examples_by_eps.png)

The ten are the first test images that are correct when clean and flip at 8/255, so they were picked for susceptibility and their per-budget rates are not population rates. They do show that the breaking point belongs to each sample, since the cat in the first column survives 2/255 and falls at 4/255 while the others are gone at 2/255. At 16/255 the perturbation shows as a visible dither, which puts that budget outside the imperceptibility premise and is part of why 8/255 is the field's standard.

| eps | FGSM accuracy | mean L-inf |
|:--|--:|--:|
| 2/255 | 0.3590 | 0.007843 |
| 4/255 | 0.2390 | 0.015686 |
| 8/255 | 0.1660 | 0.031373 |
| 16/255 | 0.1200 | 0.062745 |

Clean accuracy on these first 1,000 test images is 0.9340, and the run is deterministic. At 2/255, 575 of the 934 samples that were correct before the attack have flipped. Mean L-inf averages each sample's largest pixel change, so it reaches the budget once a single pixel saturates and says nothing about how much of the budget was spent overall. The raw numbers are in [`clean_vs_adversarial.csv`](experiments/results/clean_vs_adversarial.csv).

## Attack comparison

Three attacks against the same naturally trained ResNet-18 on the same 1,000 images, at 8/255 for the L-infinity attacks, run on CPU.

| attack | accuracy | success | mean L2 |
|:--|--:|--:|--:|
| none | 0.9340 | 0.0000 | 0.000000 |
| FGSM | 0.1660 | 0.8223 | 1.723553 |
| PGD-20 | 0.0000 | 1.0000 | 1.322516 |
| PGD-50 | 0.0000 | 1.0000 | 1.378558 |
| C&W L2, 100 steps | 0.0000 | 1.0000 | 0.230860 |

Mean L-inf is 0.031373 for FGSM and both PGD runs, the full 8/255, and 0.024777 for C&W. The raw numbers are in [`robustness_table.csv`](experiments/results/robustness_table.csv).

A success is a sample classified correctly before the attack and incorrectly after it, counted over the 934 samples that started correct, so success and accuracy are on different denominators. Over the full thousand they must sum to clean accuracy, which is the check on the definition. FGSM's 0.8223 of 934 is 768 images, or 0.7680 of the thousand, and 0.1660 plus 0.7680 is 0.9340.

Every L-infinity attack here has the same 8/255 cap, and a perturbation at the full budget on every pixel of a 3x32x32 image has an L2 of 1.7388. FGSM spends 99.1% of that ceiling and leaves 16.6% of images correct, while PGD-20 spends 76.1% and leaves none, so iteration pays off through the direction of the step.

C&W is an L2 attack with no L-infinity constraint, so its accuracy belongs to a different threat model from the rows above. It measures minimum distortion, which is 5.7 times below PGD-20's L2 and 6.0 times below PGD-50's. Minimum distortion is the more informative robustness statistic in general, because it does not saturate at either end as fixed-budget accuracy does. The implementation fixes the penalty at c = 1 and skips the paper's per-example binary search, so 0.230860 is an upper bound on what a full search would find.

## PGD adversarial training

The same ResNet-18 trained against a 7-step PGD adversary at 8/255 with step size 2/255, following Madry et al. (2018). It ran for 30 epochs on 45,000 images, with 5,000 held out for checkpoint selection, using SGD at lr 0.1 with decays after epochs 15 and 22, training seed 0 and the train/validation split drawn at seed 12345. Training took two hours on a T4 at 239 seconds per epoch and peaked at 1.41 GB of GPU memory. Epoch 26 was selected by held-out robust accuracy under PGD-10 on a fixed 1,024-image validation subset. Every figure below uses PGD-20 with ten restarts, and the test set was used once, after selection.

| model | clean | robust (PGD-20, 10 restarts) |
|:--|--:|--:|
| naturally trained | 0.9343 | 0.0000 |
| PGD trained | 0.7803 [0.7721, 0.7883] | 0.4724 [0.4626, 0.4822] |

These are on the full 10,000-image test set with 95% Wilson intervals. The defence buys 47.2 points of robust accuracy for 15.4 points of clean accuracy. Rice, Wong and Kolter (2020) reach about 53% robust and 82% clean with a pre-activation ResNet-18 at 200 epochs, so this run lands 6 and 4 points below at 15% of that budget.

On the 1,000-image subset, row for row with the natural model:

| attack | accuracy | success | mean L2 |
|:--|--:|--:|--:|
| none | 0.7920 | 0.0000 | 0.000000 |
| FGSM | 0.5250 | 0.3371 | 1.729898 |
| PGD-20 | 0.4660 | 0.4116 | 1.685636 |
| PGD-50 | 0.4620 | 0.4167 | 1.692547 |
| C&W L2, 100 steps | 0.2540 | 0.6793 | 0.717793 |

Mean L-inf is 0.031373 for FGSM and PGD and 0.165916 for C&W. Every figure in this section comes from [`robustness_analysis.csv`](experiments/results/pgd_at_30ep/robustness_analysis.csv), which also holds Wilson intervals for every row, the single-restart variants, the attackable and broken counts behind each success rate, and the distortion quartiles. The norm columns here are its `mean_linf_success` and `mean_l2_success`, averaged over successful attacks only, since a perturbation that failed to flip a label costs no distortion. The file's `mean_linf_all` and `mean_l2_all` average over every sample and are different numbers. `python -m experiments.export_cached_analysis` regenerates the file from per-sample caches, so no figure here was copied by hand.

### Restarts changed nothing measurable

Ten random restarts, keeping the strongest per sample, moved PGD-20 from 0.4690 to 0.4660, which takes the broken count from 323 to 326 of the 792 attackable samples, and moved PGD-50 by the same three images. Three samples broke only with restarts and none broke only without them.

A single random start is the usual way a defence comes to look stronger than it is. A weak start gets stuck when a defence obscures gradients, but adversarial training removes adversarial examples, so restarts have nothing hidden to expose. The transfer result below points the same way.

### All four obfuscated-gradient checks pass

Athalye, Carlini and Wagner (2018) list behaviours of defences that only make gradients uninformative. Four can be checked here and all four hold.

| check | result |
|:--|:--|
| unbounded PGD-50 reaches 0 | accuracy 0.0000 (`pgd-50 unbounded` row) |
| accuracy falls with budget | monotone across the four `pgd-20 x10 sweep` rows |
| iterative beats single-step | PGD-20 0.4660 and PGD-50 0.4620 against FGSM 0.5250 |
| transfer is weaker than white-box | 0.7810, breaking 15 of 792 (1.9%) against 41.2% |

The transferred examples were crafted on the naturally trained model. Accuracy under transfer falls by 11 samples where 15 broke, because four samples that were already wrong land on the correct label under the transferred perturbation.

The evaluation also recomputes the PGD-20 row through an independent code path and matches it to within 1e-12, the project's only direct test that the deterministic cuDNN configuration holds. That recomputation is the sweep row at the training budget, which is why it sits beside `pgd-20 x10` with the same accuracy under another name.

### Robustness falls away past the training budget

PGD-20 at ten restarts on the 1,000-image subset, from the four `pgd-20 x10 sweep` rows:

| eps | defended | natural |
|:--|--:|--:|
| 2/255 | 0.7310 | 0.0000 |
| 4/255 | 0.6660 | 0.0000 |
| 8/255 | 0.4660 | 0.0000 |
| 16/255 | 0.1520 | 0.0000 |

Trained at 8/255, the model keeps 15.2% at twice that budget, so the defence still helps outside its training range while the margin collapses. Robustness from adversarial training is tied to the epsilon it was trained at, and a robust accuracy quoted without its budget says very little.

### C&W needs three times the distortion

Against the defended model, C&W's mean L2 over 538 broken samples is 0.717793, up from 0.230860 on the natural model, a factor of 3.11. The median is 0.664148, the interquartile range [0.365128, 1.022333] and the maximum 2.306616, so a tail of hard samples pulls the mean up and the median is the better single figure. These are the `q1_l2_success`, `median_l2_success`, `q3_l2_success` and `max_l2_success` columns of the `cw_l2` row. Its mean L-inf of 0.165916 is 5.3 times the 8/255 budget, which is why its accuracy of 0.2540 is never read beside the PGD rows. This is also where minimum distortion earns its place, since fixed-budget accuracy saturates at both ends and the distortion an attacker must spend does not.

### PGD works harder against the defence

Against the L2 ceiling of 1.7388, PGD-20 spends 96.9% of the available perturbation on the defended model and 76.1% on the natural one. The natural model breaks partway into the ball, and the defended one pushes the attack out to the corners.

### Adversarial predictions do not collapse

Over the 326 subset samples broken by PGD-20 at ten restarts, predictions spread across all ten classes. Frog is the largest at 50 samples (15.3%, against a uniform 10%) and airplane the smallest at 24 (7.4%). The concentration visible in ten FGSM images at 16/255 does not hold at population scale. Full counts are in [`adversarial_class_distribution.csv`](experiments/results/pgd_at_30ep/adversarial_class_distribution.csv).

## Design

Attacks are pure functions over a model. They take input gradients with `torch.autograd.grad`, so they never touch model state, mutate their inputs or leave gradient side effects, and they work inside `torch.no_grad()` evaluation loops. Budgets are set once, in `[0, 1]` pixel space, and dataset normalisation lives in a `NormalizedModel` wrapper, so attack code never sees normalisation constants and the budget is measured where the images live. The test suite enforces this contract for every attack.

Adversarial examples are generated in eval mode during training, so the attack's forward passes leave BatchNorm's running statistics alone and the training threat model matches the evaluation harness. As a consequence those statistics come from the adversarial distribution alone, which is part of why clean accuracy lands well below the natural model's.

Evaluation is deterministic. PGD's random start is seeded per call, so a rerun on the same device reproduces the CSV byte for byte, and multi-restart PGD seeds each restart separately so that restart zero matches a single-restart run. Results depend on batch size, since one call handles one batch.

Reported figures come from per-sample predictions. Each evaluation caches predictions, labels and per-sample norms, and `experiments/export_cached_analysis.py` reduces the caches to the results file, checking that no cache is left unpublished and that every recomputed row agrees with the committed one.

<details>
<summary>Layout</summary>

```
attacks/          FGSM, PGD, Carlini-Wagner
defenses/         PGD adversarial training
models/           ResNet-18 (CIFAR stem) and the normalisation wrapper
tests/            pytest suite, including integration tests against the trained model
experiments/      evaluation scripts, the training notebook, and results (CSV, figures)
```

</details>

## Reproducing the results

Setup is in the root README. From the toolkit root, with the trained checkpoint and a local CIFAR-10 copy in place, the epsilon sweep, the attack comparison and the defended results file each come from one command.

<details>
<summary>Commands, paths and devices</summary>

```powershell
python -m experiments.fgsm_sweep              # the epsilon sweep and its figure
python -m experiments.robustness_eval         # the attack comparison table
python -m experiments.export_cached_analysis  # the defended results file, from the caches
```

Paths default to their repository locations and can be overridden with `CIFAR10_DATA_ROOT` and `CIFAR10_RESNET18_CKPT`. Dataset downloading is disabled on purpose. Both attack scripts use CUDA when it is available. The natural-model tables were produced on CPU, where `robustness_eval` takes a few minutes, mostly C&W. Accuracies are device independent, the norm columns can differ in their last decimals between devices, and the defended tables come from a T4 under torch 2.10.0+cu128.

`export_cached_analysis` needs no GPU and no checkpoint, since it reads only the cached per-sample outcomes. By default it writes nothing and reports every difference from the committed file, and it overwrites only under `--write`.

Adversarial training runs from `experiments/adversarial_training.ipynb` on a GPU, two hours on a T4 for 30 epochs plus about forty minutes for the full evaluation. Every expensive measurement is cached under `experiments/results/pgd_at_30ep/cache/`, so an interrupted session resumes where it stopped. The per-epoch trace is in [`adv_training_history.csv`](experiments/results/pgd_at_30ep/adv_training_history.csv) and the run configuration in [`adv_training_config.json`](experiments/results/pgd_at_30ep/adv_training_config.json).

The trained checkpoint is not committed. It is 44,773,451 bytes with MD5 `677927be486d59d3728d2893868b3598` and stores a bare `state_dict` for the ResNet-18 in `models/`, so it loads with `load_state_dict` and carries no optimiser state.

</details>

<details>
<summary>Tests</summary>

```powershell
pytest tests/test_attacks.py -v        # 45 items; slow tests need checkpoint and data
pytest -m "not slow"                   # contract tests only, no checkpoint or data needed
```

The suite collects 45 items after parametrisation over epsilon and targeting: 17 for FGSM, 16 for PGD, 11 for C&W, and one shared wiring check that the checkpoint loads and receives inputs in the space it expects. Four are marked slow, and two of those are empirical, asserting that PGD is at least as strong as FGSM and that C&W flips a meaningful fraction of a batch. Contract tests constrain shape, so a subtly weak attack passes all of them and only an empirical assertion catches it. The full run takes about 349 seconds on CPU, mostly C&W.

</details>

## Limitations

Every figure comes from one training run at one seed, so nothing here separates a property of PGD adversarial training from a property of this run. The Wilson intervals cover test-set sampling alone and say nothing about training variance. A second seed is the one change that would turn this run into a measurement.

Thirty epochs is too short for robust overfitting to appear. Held-out robust accuracy after the first decay climbs from 0.4502 at epoch 16 to a peak of 0.4961 at epoch 26 and closes at 0.4932, so the trace rises to the selected epoch and then drifts flat. Rice, Wong and Kolter describe a sustained decline after the first decay, and this run shows none. The 0.046 spread is well above the 0.016 standard error of one measurement on the 1,024-image subset, so this describes the shape of the trace and makes no claim that individual epochs are indistinguishable. Testing for the effect properly would take sixty epochs.

Checkpoint selection uses PGD-10 on 1,024 images while every headline figure uses PGD-20 with ten restarts on the full test set. Choosing epoch 26 was therefore cheaper and slightly noisier than a full-strength selection would have been.

The natural model's C&W row fixes the penalty, so it reports an upper bound on minimum distortion. That model's attacked rows live in [`robustness_table.csv`](experiments/results/robustness_table.csv) and are not regenerated from per-sample caches, so they carry no confidence intervals and no explicit averaging population.

AutoAttack (Croce and Hein, ICML 2020) is the standard for any robustness claim, and a hand-rolled PGD number does not replace it. Nothing here has been run against it, and it would be the most credible single addition.

## References

Goodfellow, Shlens and Szegedy (2015), Explaining and harnessing adversarial examples, ICLR 2015. Szegedy et al. (2014), Intriguing properties of neural networks, ICLR 2014. Madry et al. (2018), Towards deep learning models resistant to adversarial attacks, ICLR 2018. Carlini and Wagner (2017), Towards evaluating the robustness of neural networks, IEEE S&P 2017. Athalye, Carlini and Wagner (2018), Obfuscated gradients give a false sense of security, ICML 2018. Rice, Wong and Kolter (2020), Overfitting in adversarially robust deep learning, ICML 2020. Croce and Hein (2020), Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks, ICML 2020.
