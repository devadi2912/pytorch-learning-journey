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

**Evaluation note:** The classifier notebook is named to reflect a 99.7% accuracy experiment. Test accuracy can vary between runs when the data split and model initialization are not fixed with a random seed; use the saved notebook output as the record for that run.

### 05. Dataset and DataLoader

This folder focuses on how PyTorch represents datasets, retrieves individual samples, creates mini-batches and feeds data into a model. It progresses from manual tensor slicing to reusable `Dataset` and `DataLoader` abstractions, custom batch collation, and two end-to-end tabular classification experiments.

- [x] Tensor slicing and indexing across one-dimensional and multi-dimensional tensors
- [x] Understanding views, slices, strides and selecting subsets of tensors
- [x] Adding dimensions with `None` / `torch.newaxis` and using ellipsis indexing
- [x] Understanding batch gradient descent and its limitations
- [x] Implementing full-batch gradient descent with a training loop
- [x] Implementing mini-batch gradient descent manually using tensor slicing
- [x] Comparing full-batch and mini-batch training behaviour
- [x] Understanding why manual batch slicing becomes difficult to maintain
- [x] Generating synthetic classification datasets with Scikit-learn's `make_classification()`
- [x] Exploring synthetic regression data with `make_regression()`
- [x] Experimenting with binary and multiclass synthetic classification data
- [x] Converting NumPy arrays into PyTorch tensors using `torch.from_numpy()`
- [x] Understanding the purpose of `torch.utils.data.Dataset`
- [x] Creating custom Dataset classes by subclassing `Dataset`
- [x] Implementing `__init__()`, `__len__()` and `__getitem__()`
- [x] Retrieving individual feature-label pairs from a Dataset
- [x] Understanding lazy/on-demand data access and why it matters for large datasets
- [x] Understanding the purpose of `torch.utils.data.DataLoader`
- [x] Creating mini-batches with `batch_size`
- [x] Shuffling samples between epochs with `shuffle=True`
- [x] Understanding `SequentialSampler` and `RandomSampler`
- [x] Exploring custom samplers and the motivation for sampling imbalanced datasets
- [x] Understanding `num_workers` and parallel data loading
- [x] Understanding `drop_last` and incomplete final batches
- [x] Understanding the default collate operation and the `collate_fn` parameter
- [x] Writing a custom `collate_fn` to batch variable-length sequences
- [x] Padding variable-length samples with `torch.nn.utils.rnn.pad_sequence()`
- [x] Iterating over batches and integrating a DataLoader into a model training loop

**Key takeaway:** A `Dataset` defines how individual samples are accessed; a `DataLoader` controls how those samples are grouped, sampled and delivered to the training loop. A custom `collate_fn` gives control over how a list of samples is assembled into a batch — especially useful when samples have different lengths or structures.

#### End-to-end project 1: Titanic Survival Prediction

Applied the concepts from the folder to an 891-row Titanic passenger dataset and built a binary classifier to predict the `Survived` target.

- Removed `PassengerId`, `Name`, `Ticket` and `Cabin` for the initial experiment.
- One-hot encoded `Embarked` and mapped `Sex` to binary values.
- Imputed missing `Age` values and retained useful features including `Pclass`, `SibSp`, `Parch` and `Fare`.
- Separated features and target, then created a 70:30 train-test split.
- Standardized features and converted the resulting arrays into `float32` PyTorch tensors.
- Implemented a custom `titanicDataset` with the three required Dataset methods.
- Used DataLoaders with a batch size of 16; shuffled training batches and kept test batches in sequential order.
- Built a feed-forward network with the architecture `9 → 9 → 1`, using ReLU in the hidden layer and Sigmoid for the binary output.
- Trained with mini-batch gradient descent for 100 epochs using `nn.BCELoss` and `torch.optim.SGD`.
- Evaluated the model in evaluation mode with gradient tracking disabled and a 0.5 probability threshold.
- Inspected the model's architecture and parameter count with `torchinfo.summary()`.

**Saved notebook result:** **85.82% test accuracy** with a test loss of **0.3727**. This is the result recorded in the notebook output; it may vary across runs because the train-test split and model initialization are not fixed with explicit random seeds.

**Known limitations to revisit:** the current notebook imputes the age mean before splitting, so the imputation step uses information from the full dataset; the two missing `Embarked` values become all-zero one-hot rows; and the experiment would benefit from a stratified, seeded split. The notebook also contains a small `torchinfo.summary()` argument typo (`imput_size` rather than `input_size`) even though the displayed model summary was produced.

#### End-to-end project 2: Wisconsin Breast Cancer Classification

Revisited the Wisconsin Breast Cancer dataset and applied the Dataset/DataLoader pipeline to a second binary classification task.

- Loaded the dataset from Hugging Face and removed the `id` and `Unnamed: 32` columns.
- Separated the 30 numerical features from the `diagnosis` target.
- Used an 80:20 train-test split and standardized features with `StandardScaler`.
- Encoded the diagnosis labels and converted features and labels into `float32` tensors.
- Implemented a custom `cancer_dataset` class with `__init__()`, `__len__()` and `__getitem__()`.
- Created training and testing DataLoaders with a batch size of 32.
- Built a feed-forward network with the architecture `30 → 15 → 1`, using ReLU and Sigmoid activations.
- Trained for 200 epochs using mini-batch gradient descent, `nn.BCELoss` and `torch.optim.SGD`.
- Evaluated the model using a 0.5 threshold, accumulated test loss across batches and calculated overall test accuracy.
- Used `torchinfo.summary()` to inspect the model.

**Saved notebook result:** **95.61% test accuracy** and **0.1898 test loss**.

**Important distinction:** this is a separate experiment from the earlier breast-cancer classifier in Folder 04. Here, the focus is not only building a neural network, but also integrating a custom Dataset and DataLoader into the training and evaluation pipeline.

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
│   ├── 06_collate_fn_parameter_DataLoader.ipynb
│   ├── 07_titanic_dataset_model_evalulation_83.7%.ipynb
│   └── 08_breast_cancer_dataset_model_evalulation_95.61%.ipynb
│
└── README.md
```

## 🌱 What's Next?

**Folder 05 is complete.** The next folder will focus on understanding and building an Artificial Neural Network (ANN) using a Kaggle fashion-image dataset containing approximately 6,000 images.

The upcoming work will move from tabular data to image data: understanding how images are represented as tensors, preparing image datasets and labels, and learning how an ANN processes image inputs for classification. The goal is to understand the architecture and training process rather than simply use a prebuilt model.

---

**Learning by building, experimenting and documenting.**

Maintained by [Aditya Pramanik](https://github.com/devadi2912)
