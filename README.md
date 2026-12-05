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
- [x] Separating independent features (`X`) and target labels (`y`)
- [x] Splitting data into training and testing sets using `train_test_split()`
- [x] Feature standardization using `StandardScaler`
- [x] Encoding categorical target labels using `LabelEncoder`
- [x] Understanding data leakage and fitting preprocessing objects only on training data
- [ ] Converting the processed features and labels into PyTorch tensors
- [ ] Understanding tensor data types and shapes for classification
- [ ] Creating PyTorch `Dataset` and `DataLoader` objects
- [ ] Understanding batches, shuffling and data loading

### 04. Neural Network Fundamentals

- [ ] Understanding the architecture of a neural network
- [ ] Building a neural network using `torch.nn`
- [ ] Layers, weights, biases and parameters
- [ ] Activation functions
- [ ] Forward propagation
- [ ] Loss functions for classification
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
| Scikit-learn | Data splitting, preprocessing and evaluation utilities |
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
│   ├── 01_pandas_intro.ipynb
│   ├── 02_loading_file_from_hugging_face_as_dictionary_object.ipynb
│   ├── 03_loading_data_directly_into_pandas_from_HuggingFace.ipynb
│   ├── 04_splitting_of_data_frame.ipynb
│   ├── 05_StandardScaler.ipynb
│   └── 06_LabelEncoder.ipynb
│
└── README.md
```

Each notebook focuses on a particular concept, with explanations, code experiments and implementations.

## 📈 Overall Roadmap

- [x] PyTorch tensor fundamentals
- [x] Automatic differentiation and Autograd
- [ ] Data preparation and conversion to PyTorch tensors
- [ ] Dataset and DataLoader
- [ ] Neural network fundamentals
- [ ] MLPs and model training
- [ ] Convolutional Neural Networks (CNNs)
- [ ] Recurrent Neural Networks (RNNs, LSTMs and GRUs)
- [ ] Attention and Transformers
- [ ] Practical Deep Learning projects

## 🌱 What's Next?

The data preparation stage is nearly complete. The next step is to convert the preprocessed training and testing data into PyTorch tensors, making sure that feature tensors use an appropriate floating-point data type and target tensors have the shape and data type required by the selected classification loss function.

After tensor conversion, the pipeline will move to PyTorch `Dataset` and `DataLoader` objects to understand batching, shuffling and efficient data loading.

Once the data pipeline is ready, the next milestone is to build and train a binary-classification neural network using `torch.nn`, implement the training loop, and evaluate its performance on unseen test data.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
