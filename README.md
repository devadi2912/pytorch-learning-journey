# PyTorch Learning Journey 🚀

A hands-on journey into Deep Learning with PyTorch — learning the concepts, implementing them from scratch, and documenting each experiment along the way.

This repository is my practical learning journal. It contains topic-wise Jupyter notebooks covering tensor operations, automatic differentiation, data preparation, and neural network implementation — progressing from low-level tensor operations to PyTorch's higher-level APIs.

## 🎯 Objective

Build a strong foundation in Deep Learning by understanding how neural networks work under the hood before moving on to higher-level PyTorch APIs and architectures.

The approach is simple: learn a concept, implement it, experiment with it, and document what I discover.

## 📚 Learning Progress

### 01. PyTorch Fundamentals

- [x] Introduction to PyTorch
- [x] Tensor creation and initialization
- [x] Tensor attributes, dimensions, shapes and data types
- [x] Mathematical, arithmetic, reduction and matrix operations
- [x] Comparison operators and special functions
- [x] In-place operations and tensor copying
- [x] Reshaping and manipulating tensors
- [x] NumPy and PyTorch interoperability
- [x] GPU device fundamentals

### 02. Automatic Differentiation — Autograd

- [x] Automatic differentiation and computational graphs
- [x] Manual perceptron prediction
- [x] Perceptron prediction using Autograd
- [x] Gradient calculation with `backward()`
- [x] Gradients for scalar and non-scalar outputs
- [x] Clearing accumulated gradients
- [x] Disabling gradient tracking with `torch.no_grad()`

### 03. Data Preparation and the PyTorch Training Pipeline

- [x] Introduction to Pandas and DataFrames
- [x] Loading datasets from Hugging Face
- [x] Inspecting datasets, columns and missing values
- [x] Selecting rows and columns using `iloc`
- [x] Separating independent features (`X`) and target labels (`y`)
- [x] Training/testing split using `train_test_split()`
- [x] Feature standardization using `StandardScaler`
- [x] Encoding target labels using `LabelEncoder`
- [x] Avoiding data leakage during preprocessing
- [x] Converting NumPy arrays into PyTorch tensors
- [x] Understanding tensor shapes and data types for model training

### 04. First Neural Network — Binary Classification

Implemented a single-neuron binary classifier using raw PyTorch tensor operations.

- [x] Defining a custom neural network class
- [x] Initializing weights and bias with gradient tracking
- [x] Implementing the forward pass using matrix multiplication
- [x] Applying the sigmoid activation function
- [x] Implementing Binary Cross-Entropy loss
- [x] Understanding loss calculation and numerical stability
- [x] Backpropagation using `loss.backward()`
- [x] Updating parameters manually using gradient descent
- [x] Clearing gradients after every parameter update
- [x] Training over multiple epochs
- [x] Evaluating predictions on the test split
- [x] Calculating classification accuracy

**First training experiment:** Wisconsin Diagnostic Breast Cancer dataset — predicting whether a tumour is malignant or benign using numerical diagnostic features.

### 05. Neural Networks with PyTorch's `torch.nn` Module

Moving from manually defining neural-network operations to building models with PyTorch's neural-network API.

**Completed so far**

- [x] Understanding why custom models inherit from `nn.Module`
- [x] Initializing the parent class using `super().__init__()`
- [x] Defining layers inside the model constructor
- [x] Implementing the `forward()` method
- [x] Using `nn.Linear` to create fully connected layers
- [x] Using activation modules such as `nn.Sigmoid` and `nn.ReLU`
- [x] Passing inputs through a model using `model(features)`
- [x] Inspecting layer weights and biases
- [x] Understanding learnable parameters and automatic gradient tracking
- [x] Building a multi-layer neural network
- [x] Exploring common layers, activation functions, loss functions and containers conceptually
- [x] Inspecting model architecture using `torchinfo.summary()`

**Up next**

- [ ] Understanding PyTorch optimizer classes and parameter updates
- [ ] Exploring `nn` containers, especially `nn.Sequential`
- [ ] Understanding and selecting built-in loss functions
- [ ] Rebuilding the Wisconsin Breast Cancer classifier using `nn.Module`
- [ ] Training the refactored model with a built-in loss function and optimizer
- [ ] Building a reusable training and evaluation loop

### 06. Data Loading and Training Improvements

- [ ] Creating custom PyTorch `Dataset` objects
- [ ] Using `DataLoader` for batching and shuffling
- [ ] Understanding mini-batch gradient descent
- [ ] Training and validation workflows
- [ ] Monitoring overfitting and model generalization

### 07. Deep Learning Architectures

**Multilayer Perceptrons (MLPs)**

- [ ] Building deeper neural networks
- [ ] Understanding model capacity and overfitting
- [ ] Regularization and dropout

**Convolutional Neural Networks (CNNs)**

- [ ] Convolution, filters and feature maps
- [ ] Strides, padding and pooling
- [ ] Building CNNs for image classification

**Recurrent Neural Networks (RNNs)**

- [ ] Sequential data and recurrent connections
- [ ] Vanilla RNNs, LSTMs and GRUs
- [ ] Sequence modelling

### 08. Advanced Deep Learning

- [ ] Attention mechanisms
- [ ] Transformer architecture
- [ ] Working with pretrained models
- [ ] Transfer learning and fine-tuning
- [ ] Experiment tracking and model optimization

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Tensor operations, autograd and neural networks |
| NumPy | Numerical computation |
| Pandas | Data loading and manipulation |
| Scikit-learn | Data splitting, preprocessing and evaluation |
| Hugging Face Datasets | Dataset access |
| Google Colab | Notebook execution and GPU experimentation |
| Git & GitHub | Version control and documentation |

## 📂 Repository Structure

```text
pytorch-learning-journey/
│
├── 01_tensor_fundamentals/
│   ├── 01_tensors.ipynb
│   ├── 02_data_types.ipynb
│   ├── 03_mathematical_operations.ipynb
│   ├── 04_reduction_operations.ipynb
│   ├── 05_matrix_operations.ipynb
│   ├── 06_comparison_operators.ipynb
│   ├── 07_special_functions.ipynb
│   ├── 08_inplace_operations.ipynb
│   ├── 09_copying_tensor.ipynb
│   ├── 10_utilizing_gpu.ipynb
│   ├── 11_reshaping_tensors.ipynb
│   └── 12_numpy_and_pytorch.ipynb
│
├── 02_autograd_fundamentals/
│   ├── 01_introduction_to_autograd.ipynb
│   ├── 02_introduction_to_autograd.ipynb
│   ├── 03_manual_perceptron_prediction.ipynb
│   ├── 04_autograd_perceptron_prediction.ipynb
│   ├── 05_backward_function.ipynb
│   ├── 06_clearing_gradients.ipynb
│   └── 07_disable_gradient_descent.ipynb
│
├── 03_pytorch_training_pipeline/
│   ├── 01_pandas_intro.ipynb
│   ├── 02_loading_file_from_hugging_face_as_dictionary_object.ipynb
│   ├── 03_loading_data_directly_into_pandas_from_HuggingFace.ipynb
│   ├── 04_splitting_of_data_frame.ipynb
│   ├── 05_StandardScaler.ipynb
│   ├── 06_LabelEncoder.ipynb
│   ├── 07_preprocessing_numpy_to_tensors.ipynb
│   ├── 08_neural_network_class.ipynb
│   └── 09_First_Model_Training.ipynb
│
├── 04_nn.Module_pytorch/
│   ├── 01_intorduction_to_nn.Module_first_class.ipynb
│   └── 02_first_multi_layerd_Neural_Network_nn.Module.ipynb
│
└── README.md
```

## 🌱 What's Next?

The first neural network was implemented from the ground up using tensor operations and Autograd. The next stage is to understand how PyTorch manages model parameters and training through its `torch.nn` and `torch.optim` APIs.

I'll first explore optimizers and containers, then revisit the Wisconsin Breast Cancer classification problem and rebuild the network using `nn.Module` and PyTorch's built-in loss functions. This will make it possible to compare the manual implementation with the more idiomatic PyTorch workflow.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
