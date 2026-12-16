# LeNet-5 on MNIST: from the classic architecture to a regularised, lighter CNN


A small, self-contained study of a LeNet-5-style convolutional network on MNIST handwritten digits. Starting from a classic baseline, I add one modern ingredient at a time (optimizer, activation and initialization, Batch Normalization, Dropout, Global Average Pooling) and measure the effect of each.
 
The notebook is divided into two parts:
 
1. **Single runs (one seed).** Three models are built, trained and compared in turn: the classic LeNet-5-style baseline, a modernised version (ReLU, He initialization, Adam, Batch Normalization, Dropout) and a version with Global Average Pooling instead of the dense head. They give a first, intuitive picture, but with a single seed their differences are not conclusive.
2. **Multiple seeds (ablation).** The ingredients are added one at a time, and every variant is trained with 3 different seeds. This part gives mean ± std, so it is the one reported in the Results section below


### Goal
1. Re-implement LeNet-5 in Keras (functiona API) and establish a baseline.
2. Measure what regularization and a modern training setup add to it.
3. Replace the fully connected head with Global Average Pooling and quantify the effect on parameters and accuracy.

### Data
In this work I've used the well-know MNIST dataset:

- MNIST, 28x28 grayscale digits, 10 classes, loaded with **tensorflow_datasets**.
- Split: 54,000 train/6,000 validation (taken from the official training set) and the 10,000 image official test set, used only for the final evaluation.
- Pixel are rescaled to [0,1] by a **Rescaling** layer inside the model.
- Input data pipeline: **cache** -> **shuffle** -> **batch(128)** --> **prefetch(AUTOTUNE)**.

### Models

All models, both in the first and second part, share the same backone. Especially, in the second part, this structure is generalized by the **build_lenet** function:

**Rescaling -> Conv(6, 5x5) -> AvgPool -> [BN] -> Conv(16, 5x5) -> AvgPool -> [BN] -> Conv(120, 5x5) -> head -> [BN] -> [Dropout 0.3] -> Dense(10, softmax)**

**Padding.** All convolutions use *padding='same'*, not *'valid'* as in the original LeNet-5, where the 5x5 convolutions shrink the feature maps (down to 1x1 before the dense layers). I chose it for two reasons:
 
- It keeps the size of the feature maps unchanged by the convolutions (28x28 -> 14x14 -> 7x7, reduced only by the pooling layers), so the 28x28 MNIST images are used directly, without padding them to 32x32 as the original does.
- It leaves a 7x7 feature map after the last convolution, which Global Average Pooling can average. With 'valid' that map would be 1x1, and the comparison with the dense head would be almost meaningless.

The consequence is a larger network: 545k parameters against about 62k for the original, which is why the model is called *LeNet-5-style*.

**Part 1: single runs.** Three models are trained with one seed (42): the baseline (tanh, default initialization, SGD), a modernised model (ReLU with He initialization, Adam, Batch Normalization, Dropout 0.3) and the same modernised model with Global Average Pooling instead of the dense head.
 
**Why the ablation (part 2).** The single runs have two weaknesses. First, the baseline and the modernized model differ in several things at once (optimizer, activation, initialization, Batch Normalization, Dropout), so the improvement cannot be attributed to any one of them. Second, with a single seed, differences of a few tenths of a point cannot be told apart from random variation (weight initialization, data order, dropout). The ablation addresses both: it adds one change at a time, and every variant is trained with 3 different seeds (0, 1, 2).

The variants of part 2 are cumulative, each row adds one change to the previous one:
 
| # | Variant | Change |
|---|---|---|
| 1 | Baseline | tanh, default initialization, SGD |
| 2 | + Adam | optimizer: SGD -> Adam |
| 3 | + ReLU / He | activation tanh -> ReLU, He normal initialization |
| 4 | + BatchNorm | Batch Normalization after each pooling and before the output |
| 5 | + Dropout | Dropout(0.3) before the output layer |
| 6 | + Global pooling | **Flatten + Dense(84)** -> **GlobalAveragePooling2D** |

## Results
 
Accuracy on the validation set and on the official test set, mean ± std over 3 seeds.
 
| # | Variant | Val. accuracy | Test accuracy | Parameters |
|---|---|---|---|---|
| 1 | Baseline (tanh, SGD) | 94.90 ± 0.20 % | 95.09 ± 0.07 % | 545,546 |
| 2 | + Adam | 97.90 ± 0.21 % | 98.12 ± 0.07 % | 545,546 |
| 3 | + ReLU / He | 98.92 ± 0.25 % | 98.94 ± 0.11 % | 545,546 |
| 4 | + BatchNorm | 98.98 ± 0.29 % | 99.02 ± 0.19 % | 545,970 |
| 5 | + Dropout | 99.04 ± 0.07 % | 99.04 ± 0.03 % | 545,970 |
| 6 | + Global pooling | 98.88 ± 0.35 % | 98.89 ± 0.32 % | 52,470 |
 
![Test accuracy by variant](images/ablation_test_accuracy.png)

## Key takeaways
 
- **The optimizer and the activation do most of the work.** Going from SGD to Adam adds about 3 points of test accuracy, and ReLU with He initialization adds another 1.
- **Batch Normalization, Dropout and Global pooling show no measurable change in accuracy on MNIST.** Their differences (0.1 point or less) are smaller than the variation between seeds.
- **Global Average Pooling gives about 10x fewer parameters** (545,970 -> 52,470) at no measurable cost in accuracy.
- Time per epoch differs by only a few tenths of a second between variants (about 1.3-1.5 s) and is not conclusive.


## Limitations
 
- Only 3 seeds and 10 epochs per run, with no hyperparameter search.
- MNIST is nearly saturated, so small differences between the top variants cannot be resolved.
- The network is *LeNet-5-style*: it uses padding='same' everywhere, so it has 545k parameters, against about 62k for the original 1998 architecture.
- The ablation is cumulative, so the effect of a component can depend on what was already added before it.

## Reference
 
LeCun, Bottou, Bengio, Haffner (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE.


## Run it
 
```bash
uv pip install tensorflow tensorflow-datasets pandas matplotlib
jupyter lab LeNet5_MNIST.ipynb
```
 
MNIST is downloaded automatically on the first run. A GPU speeds up training but is not required.
 
## Files
 
```
01-lenet5-mnist/
├── README.md
├── LeNet5_MNIST.ipynb
├── ablation_results.csv
└── images/
```
