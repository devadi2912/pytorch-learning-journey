# PyTorch Learning Journey 🚀

A hands-on journey into Deep Learning with PyTorch — from tensor fundamentals and automatic differentiation to building, training and exploring different neural network architectures.

This repository is my practical learning journal. It contains topic-wise Jupyter notebooks, code experiments, implementations and notes as I work towards developing a strong foundation in Deep Learning.

## 🎯 Objective

To understand the fundamentals of Deep Learning, learn how neural networks work under the hood, and gain practical experience implementing and training models with PyTorch.

The journey will progress from foundational concepts to architectures such as **Multilayer Perceptrons (MLPs), Convolutional Neural Networks (CNNs), and Recurrent Neural Networks (RNNs)**, before exploring more advanced topics and real-world applications.

## 📚 Learning Progress

### 01. PyTorch Fundamentals

- [x] Introduction to PyTorch
- [x] Tensor creation and initialization
- [x] Tensor attributes, dimensions, shapes and data types
- [x] Mathematical and arithmetic operations
- [x] Reduction and matrix operations
- [x] Comparison operators and special functions
- [x] In-place operations and tensor copying
- [x] Reshaping and manipulating tensors
- [x] NumPy and PyTorch interoperability
- [x] Utilizing GPU devices (fundamentals)

### 02. Automatic Differentiation — Autograd

- [x] Introduction to automatic differentiation
- [x] Computational graphs
- [x] Manual perceptron prediction
- [x] Perceptron prediction using Autograd
- [x] Gradient calculation with `backward()`
- [x] Understanding gradients for scalar and non-scalar outputs
- [x] Clearing accumulated gradients
- [x] Disabling gradient tracking

### 03. Data Preparation and the PyTorch Training Pipeline

- [x] Introduction to Pandas and DataFrames
- [x] Loading datasets from Hugging Face
- [x] Inspecting datasets, columns and missing values
- [x] Selecting rows and columns using `iloc`
- [x] Understanding why we need a train-test split
- [ ] Implementing and exploring `train_test_split()`
- [ ] Understanding features (`X`) and targets (`y`)
- [ ] Feature scaling and normalization
- [ ] Label encoding and handling categorical data
- [ ] Converting datasets into PyTorch tensors
- [ ] Creating PyTorch `Dataset` and `DataLoader` objects
- [ ] Understanding batches, shuffling and data loading

### 04. Neural Network Fundamentals

- [ ] Understanding the architecture of a neural network
- [ ] Building a neural network using `torch.nn`
- [ ] Layers, weights, biases and parameters
- [ ] Activation functions
- [ ] Forward propagation
- [ ] Loss functions
- [ ] Backpropagation in neural networks
- [ ] Optimizers and parameter updates
- [ ] Building a complete training loop
- [ ] Model evaluation and inference
- [ ] Saving and loading trained models

### 05. Deep Learning Architectures

**Multilayer Perceptrons (MLPs)**
- [ ] Building and training MLPs
- [ ] Understanding model capacity and overfitting
- [ ] Regularization, dropout and other generalization techniques

**Convolutional Neural Networks (CNNs)**
- [ ] Understanding convolution and filters
- [ ] Feature maps, strides and padding
- [ ] Pooling layers
- [ ] Building and training CNNs
- [ ] Image classification projects
- [ ] Exploring established CNN architectures

**Recurrent Neural Networks (RNNs)**
- [ ] Understanding sequential data and recurrent connections
- [ ] Vanilla RNN architecture
- [ ] Vanishing and exploding gradients
- [ ] Long Short-Term Memory (LSTM)
- [ ] Gated Recurrent Units (GRU)
- [ ] Sequence modelling and practical applications

### 06. Advanced Deep Learning

- [ ] Attention mechanisms
- [ ] Transformer architecture
- [ ] Working with pretrained models
- [ ] Transfer learning and fine-tuning
- [ ] Experiment tracking and model optimization

### 07. Practical Projects

- [ ] End-to-end neural network project
- [ ] Image classification using CNNs
- [ ] Sequence modelling using RNNs / LSTMs
- [ ] Additional practical Deep Learning experiments

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep Learning framework |
| Pandas | Data loading and manipulation |
| Scikit-learn | Data preprocessing and evaluation utilities |
| Hugging Face | Dataset access and, later, pretrained models |
| Google Colab | Notebook execution and experimentation |
| Git & GitHub | Version control and documentation |

## 📂 Repository Structure

The repository is organised into topic-wise folders containing Jupyter notebooks and practical implementations.

```text
pytorch-learning-journey/
│
├── 01_tensor_fundamentals/
│
├── 02_autograd_fundamentals/
│
├── 03_pytorch_training_pipeline/
│
└── README.md
```

New folders and notebooks will be added as the learning journey progresses.

Each notebook focuses on a particular concept, with explanations, code experiments and implementations.

## 📈 Overall Roadmap

- [x] PyTorch tensor fundamentals
- [x] Automatic differentiation and Autograd
- [ ] Data preparation and preprocessing
- [ ] Neural network fundamentals
- [ ] MLPs and model training
- [ ] Convolutional Neural Networks (CNNs)
- [ ] Recurrent Neural Networks (RNNs, LSTMs and GRUs)
- [ ] Attention and Transformers
- [ ] Practical Deep Learning projects

## 🌱 What's Next?

Continuing with the data preparation pipeline: exploring train-test splitting in practice, feature scaling, label encoding and converting the prepared dataset into PyTorch tensors.

Once the data pipeline is ready, the next milestone is to build and train a neural network from the ground up using PyTorch.

This is a long-term learning journey, and there's a lot more to explore — from MLPs to CNNs, RNNs and beyond.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
