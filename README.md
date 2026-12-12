# PyTorch Learning Journey 🚀

A hands-on journey into Deep Learning with PyTorch — learning the concepts, implementing them from scratch, and documenting each experiment along the way.

This repository is my practical learning journal. It contains topic-wise Jupyter notebooks covering tensor operations, automatic differentiation, data preparation, neural network implementation, optimization, and PyTorch's data-loading utilities.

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
- [x] Tensor slicing and indexing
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

### 04. Neural Networks with PyTorch's `torch.nn` Module

Learned to move from manually implementing neural-network operations to building and training models with PyTorch's higher-level APIs.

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

**Evaluation note:** The classifier notebook is named to reflect a 99.7% accuracy experiment. Test accuracy can vary between runs when the data split and model initialization are not fixed with a random seed; use the saved notebook output as the reproducible record for a particular run.

### 05. Dataset and DataLoader

Explored how PyTorch separates individual sample retrieval from batching and data iteration, and how mini-batch training can be implemented manually before using the built-in data-loading utilities.

- [x] Tensor slicing and indexing for selecting subsets of data
- [x] Understanding batch gradient descent and its limitations
- [x] Implementing a batch gradient descent training loop
- [x] Implementing mini-batch gradient descent with manual tensor slicing
- [x] Comparing full-batch and mini-batch training workflows
- [x] Understanding why manual batch management becomes difficult to maintain
- [x] Generating synthetic classification and regression datasets with Scikit-learn
- [x] Converting generated NumPy datasets into PyTorch tensors
- [x] Understanding the role of `torch.utils.data.Dataset`
- [x] Creating a custom Dataset by subclassing `Dataset`
- [x] Implementing `__init__()`, `__len__()` and `__getitem__()`
- [x] Retrieving individual feature-label samples through a Dataset object
- [x] Understanding the role of `torch.utils.data.DataLoader`
- [x] Creating batches with the `batch_size` parameter
- [x] Shuffling samples between epochs using `shuffle=True`
- [x] Understanding sequential and random sampling
- [x] Exploring samplers and their role in controlling sample order
- [x] Understanding DataLoader options such as `num_workers` and `drop_last`
- [x] Exploring parallel data loading with worker processes
- [x] Iterating over batches and preparing data for a model's training loop

**Key takeaway:** A `Dataset` defines how individual samples are stored and retrieved; a `DataLoader` wraps a Dataset and handles batching, sampling, shuffling and iteration. Together, they provide a reusable data pipeline for model training.

**End-to-end project — Titanic Survival Prediction:** Applied the complete PyTorch workflow to the Titanic dataset (891 passengers) as a binary classification problem. The notebook covers:

- Cleaning the DataFrame by removing identifier and high-cardinality text columns
- One-hot encoding the `Embarked` feature and mapping `Sex` to binary values
- Imputing missing `Age` values and separating features from the `Survived` target
- Creating a 70/30 train-test split, standardizing features and converting the data into PyTorch tensors
- Building a custom `Dataset` class and using `DataLoader` for mini-batches of 16 samples
- Defining a neural network with `nn.Sequential` (9 input features → 9 hidden units with ReLU → 1 sigmoid output)
- Training for 100 epochs using `nn.BCELoss`, `torch.optim.SGD` and mini-batch gradient descent
- Evaluating the trained model on the held-out test set

**Recorded result:** 83.96% test accuracy and 0.4215 test loss in the saved notebook run. Results may vary because the split and model initialization do not use fixed random seeds.

This is the first end-to-end dataset project in the journey that brings together preprocessing, custom data handling, batching, model construction, optimization and evaluation.

**Potential improvements for a more rigorous experiment:** fit the age imputer using training data only, handle the two missing `Embarked` values explicitly, use a stratified split with a fixed random seed, and disable shuffling for the test DataLoader.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Tensor operations, autograd, neural networks, optimization and data loading |
| NumPy | Numerical computation |
| Pandas | Data loading and manipulation |
| Scikit-learn | Dataset generation, data splitting, preprocessing and evaluation |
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
├── 05_Dataset_and_Dataloader_class/
│   ├── 01_tensor_splicing.ipynb
│   ├── 02_manual_mini_batch_gradient_descent_approach.ipynb
│   ├── 03_making_custom_sample_datasets_(sklearn).ipynb
│   ├── 04_Datasets_class.ipynb
│   ├── 05_DataLoader_class.ipynb
│   └── 07_titanic_dataset_model_evalulation_83.7%.ipynb
│
└── README.md
```

## 🌱 What's Next?

With tensor fundamentals, autograd, neural-network construction, optimization, and PyTorch's Dataset/DataLoader abstractions covered, the next step is to build a more complete and reusable training pipeline. I'll work on reusable training and evaluation loops, validation workflows, monitoring overfitting and generalization, and saving/loading model checkpoints. After that, I'll move toward deeper architectures such as MLPs, CNNs and RNNs.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
