# Deep Learning Portfolio
 
A series of small, self-contained projects where I apply the deep learning topics I study, each with its own notebook, README and results.
 
| # | Project | What it shows | Key result |
|---|---|---|---|
| 01 | [LeNet-5 on MNIST](01-lenet5-mnist/) | Classic CNN modernised one ingredient at a time, 3 seeds per variant | Optimizer and ReLU/He init explain most of the gain; Global Average Pooling gives ~10x fewer parameters at no measurable accuracy cost |
| 02 | [Residual CNN vs pretrained ResNet50 on CIFAR-10](02-residual-vs-pretrained/) | Plain vs residual CNN, frozen and fine-tuned ResNet50, 2 seeds | Fine-tuning gives ~94.4% test accuracy, +5 points over every other model; skip connections show no measurable benefit at this depth |
 
## Setup
 
pip install -r requirements.txt
 
Each project folder has its own README with details. Datasets are downloaded automatically.
