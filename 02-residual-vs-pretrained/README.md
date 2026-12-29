# Residual network vs pretrained ResNet50 on CIFAR-10
 
This project focuses on a basic study of CIFAR-10, which evaluates four image classifiers using identical data, augmentation methods, and assessment criteria. The models taken into account are a plain CNN, the same CNN with residual (skip) connections, a frozen pretrained ResNet50 used as a feature extractor, and the same ResNet50 with its last stage fine-tuned.
 
The notebook has two parts: 
1. First, single runs with one seed (42) give a quick look at each model. 
2. The comparison is repeated with 2 seeds (0 and 1), which gives mean ± std. 

The results reported below come from the second part.
 
## Goal

The goals of this work are the following:

1. Build a plain CNN and a residual CNN that differ **only** in the skip connections, to isolate what skip connections add.
2. Compare them with a pretrained ResNet50, first as a frozen feature extractor and then fine-tuned.
3. Compare accuracy, number of parameters and training time, not accuracy alone.
 
## Data
 
- **CIFAR-10**: 32x32 colour images, 10 classes, loaded with **'tensorflow_datasets'**.
- Split: **45,000 train / 5,000 validation** (taken from the official training set) and the **10,000-image official test set**, used only for the final evaluation.
- Batch size: 120 (375 steps per epoch). Input pipeline: *'shuffle'* -> *'batch'* -> *'prefetch'*.
- **Augmentation** (identical for every model, active only during training, placed inside the model): random horizontal flip and random translation of up to 10% (reflect padding).

## Models
 
| Model | Description |
|---|---|
| **Plain CNN** | stem convolution + 3 stages x 2 blocks (32, 64 and 128 filters), 2 convolutions per block, Batch Normalization, ReLU, strided convolutions to halve the image size at stages 2 and 3, Global Average Pooling, *'Dense(10)'* |
| **Residual CNN** | exactly the same network, with a skip connection around each block (and a 1x1 convolution on the shortcut when the shape changes) |
| **ResNet50, frozen** | ImageNet-pretrained ResNet50 without its classification head; images are enlarged to 128x128 and preprocessed with *resnet50.preprocess_input*; backbone frozen, only a new *Dense(10)* is trained |
| **ResNet50, fine-tuned** | the previous model, with the last stage (**'conv5'**) unfrozen and trained with a lower learning rate; Batch Normalization layers kept frozen |
 
Training setup: 
- Adam with a cosine learning-rate decay. 
- Plain and residual CNNs: 30 epochs from scratch, learning rate 1e-3. 
- ResNet50: 10 epochs with the frozen backbone (learning rate 1e-3), then 10 epochs of fine-tuning (learning rate 1e-4).
 
## Results
 
Mean ± std over 2 seeds. Time per epoch is measured on a laptop NVIDIA RTX 4050 (excluding the first epoch).
 
| Model | Val. accuracy | Test accuracy | Parameters | Trainable parameters | Time per epoch |
|---|---|---|---|---|---|
| Plain CNN | 89.56 ± 0.48 % | 89.11 ± 0.21 % | 687,850 | 685,994 | 20.3 s |
| Residual CNN | 89.47 ± 0.07 % | 89.29 ± 0.45 % | 698,858 | 696,618 | 23.4 s |
| ResNet50, frozen | 89.48 ± 0.20 % | 89.72 ± 0.07 % | 23,608,202 | 20,490 | 62.2 s |
| ResNet50, fine-tuned | **94.72 ± 0.17 %** | **94.35 ± 0.05 %** | 23,608,202 | 14,973,962 | 74.5 s |


![Test accuracy by model](images/test_accuracy_by_model.png)
 
## Key takeaways
 
The examination yielded the following findings:

- **Fine-tuning gives by far the largest gain:** about 94.35% test accuracy, against 89-90% for every other model. The difference (about 4.6 points over the frozen model) is much larger than the variation between seeds. The benefit probably comes from the pretrained features, learned on ImageNet, a much larger dataset than the one used here.
- **Skip connections show no measurable benefit in this network.** The plain CNN scored 89.11% and the residual CNN 89.29% on the test set (2 seeds), so the gap is small (about 0.18 points, smaller than the seed-to-seed std) and in the single-seed run it was about 0,46 points (plain 88.56% vs resnet 89.02%), so the two networks are practically equivalent here. A plausible explanation, which I did not test, is that a network with 13 convolutional layers and Batch Normalization is not deep enough for the plain version to suffer.
- **A frozen pretrained backbone is on par with the networks trained from scratch** (89.72% test against 88.11-89.29%), while training only 20,490 parameters instead of about 690,000. It is however about 3x slower per epoch, since every image goes through the whole ResNet50.
- **Cost:** fine-tuning trains about 15 million parameters and takes about 73 s per epoch, 3.5x more than the custom networks, in exchange for +5 points of accuracy.
 
## Limitations
 
Below the limitations of this work are given:

- Only 2 seeds: the standard deviations are rough estimates and the small differences (below about 0.5 points) cannot be ranked reliably.
- The training budgets differ: 30 epochs from scratch for the custom networks, 10 + 10 epochs for ResNet50, whose backbone was also pretrained on ImageNet.
- No hyperparameter search: learning rates, number of epochs, image size (128 px) and the choice of which stage to unfreeze were fixed in advance.
- Only one network depth was tested (13 convolutional layers), so the conclusion on skip connections holds only for this depth.
- CIFAR-10 images are enlarged from 32x32 to 128x128 for ResNet50, which is not their native resolution.
 
## Run it
 
```bash
uv pip install tensorflow tensorflow-datasets pandas matplotlib
jupyter lab residual_vs_pretrained.ipynb
```
 
CIFAR-10 and the ResNet50 weights are downloaded automatically on the first run. A GPU is strongly recommended: the full comparison (2 seeds, 4 models) took about 1.5 hours on a laptop RTX 4050.
 
## Files
 
```
02-residual-vs-pretrained/
├── README.md
├── residual_vs_pretrained.ipynb
├── cifar10_results.csv          # raw results of every run
└── images/
```
 
## References
 
- He, Zhang, Ren, Sun (2015). *Deep Residual Learning for Image Recognition.* arXiv:1512.03385.
- Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10).