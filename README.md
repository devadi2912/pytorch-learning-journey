# PyTorch Learning Journey 🚀

A hands-on journey into Deep Learning with PyTorch — learning the concepts, implementing them from scratch, and documenting each experiment along the way.

This repository is my practical learning journal. It contains topic-wise Jupyter notebooks covering tensor operations, automatic differentiation, data preparation, neural network implementation, and the transition from manual training workflows to PyTorch's higher-level APIs.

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

Completed the transition from manually implementing neural-network operations to building, training and evaluating models with PyTorch's higher-level APIs.

- [x] Understanding why custom models inherit from `nn.Module`
- [x] Initializing the parent class using `super().__init__()`
- [x] Defining layers inside the model constructor
- [x] Implementing the `forward()` method
- [x] Using `nn.Linear` to create fully connected layers
- [x] Using activation modules such as `nn.Sigmoid` and `nn.ReLU`
- [x] Passing inputs through a model using `model(features)`
- [x] Inspecting layer weights and biases
- [x] Understanding learnable parameters and automatic gradient tracking
- [x] Building multi-layer neural networks
- [x] Exploring PyTorch containers, including `nn.Sequential`
- [x] Simplifying forward passes by chaining layers with `nn.Sequential`
- [x] Understanding built-in loss functions such as `nn.BCELoss` and `nn.BCEWithLogitsLoss`
- [x] Understanding prediction and target tensor shape compatibility
- [x] Reshaping tensors using `squeeze()`, `reshape()` and `view()`
- [x] Exploring `torch.optim` and built-in optimization algorithms
- [x] Understanding `model.parameters()` and trainable parameters
- [x] Using `torch.optim.SGD` for automated gradient-based parameter updates
- [x] Implementing the training loop with `zero_grad()`, `backward()` and `step()`
- [x] Rebuilding the Wisconsin Breast Cancer classifier using `nn.Module`
- [x] Training and evaluating the model using a built-in loss function and optimizer
- [x] Inspecting model architecture and parameter counts using `torchinfo.summary()`

**End-to-end project:** Rebuilt the Wisconsin Breast Cancer binary classifier using `nn.Module`, `nn.Sequential`, `nn.BCELoss` and `torch.optim.SGD`. The workflow includes dataset cleaning, an 80/20 train-test split, feature standardization, target-label encoding, tensor conversion, model training and held-out test evaluation.

**Evaluation note:** The committed notebook's currently saved output reports approximately **99.12% test accuracy**. If a later run achieved 99.7%+, rerun the notebook and save its updated output so the repository and README show the same result.

### 06. Data Loading and Training Improvements

- [ ] Creating custom PyTorch `Dataset` objects
- [ ] Using `DataLoader` for batching and shuffling
- [ ] Understanding mini-batch gradient descent
- [ ] Building reusable training and evaluation loops
- [ ] Introducing validation datasets and validation workflows
- [ ] Monitoring overfitting and model generalization
- [ ] Saving and loading model checkpoints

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
| PyTorch | Tensor operations, autograd, neural networks and optimization |
| NumPy | Numerical computation |
| Pandas | Data loading and manipulation |
| Scikit-learn | Data splitting, preprocessing and evaluation |
| Hugging Face Datasets | Dataset access |
| Google Colab | Notebook execution and GPU experimentation |
| torchinfo | Model architecture and parameter summaries |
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
│   ├── 02_first_multi_layerd_Neural_Network_nn.Module.ipynb
│   ├── 03_streamlining_model_training_using_nn.Module.ipynb
│   ├── 04_sequential_containers_forNN's.ipynb
│   ├── 05_built-in_loss_functions_nn.<loss>().ipynb
│   ├── 06_torch.optim_.ipynb
│   └── 07_breast_cancer_model_accuracy[99.7%].ipynb
│
└── README.md
```

## 🌱 What's Next?

With the fundamentals of `nn.Module`, model containers, built-in loss functions and optimizers in place, the next step is to improve the training pipeline. I'll move on to custom `Dataset` classes and `DataLoader`, learn how batching and shuffling work, and build reusable training and evaluation workflows before exploring deeper architectures such as MLPs, CNNs and RNNs.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
