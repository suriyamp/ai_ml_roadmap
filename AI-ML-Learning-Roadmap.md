# AI & Machine Learning - Complete Learning Roadmap
### From Beginner to Master

---

## Phase 1: Foundation (Months 1-3)

### 1.1 Mathematics Essentials

#### Linear Algebra
- Scalars, Vectors, Matrices, Tensors
- Matrix operations: Addition, Multiplication, Transpose, Inverse
- Eigenvalues and Eigenvectors
- Singular Value Decomposition (SVD)
- Principal Component Analysis (PCA) — geometric intuition
- Vector spaces, Linear transformations, Basis and Rank

**Practice:**
- Implement matrix multiplication from scratch in Python
- Use NumPy to verify your implementations
- Visualize transformations using matplotlib

**Resources:**
- 3Blue1Brown — "Essence of Linear Algebra" (YouTube series)
- MIT 18.06 — Gilbert Strang's Linear Algebra (MIT OpenCourseWare)
- Book: "Linear Algebra and Its Applications" by Gilbert Strang

---

#### Calculus
- Derivatives and Partial Derivatives
- Chain Rule (critical for backpropagation)
- Gradients and Gradient Descent intuition
- Multivariable Calculus: Jacobians, Hessians
- Taylor Series approximations
- Integrals (for probability distributions)

**Practice:**
- Manually compute gradients of simple functions
- Implement gradient descent for `f(x) = x^2` from scratch
- Compute partial derivatives of loss functions

**Resources:**
- 3Blue1Brown — "Essence of Calculus" (YouTube series)
- Khan Academy — Multivariable Calculus
- MIT 18.01 / 18.02 (MIT OpenCourseWare)

---

#### Probability & Statistics
- Probability axioms, Conditional probability, Bayes' Theorem
- Random variables: Discrete vs Continuous
- Probability distributions: Gaussian, Bernoulli, Binomial, Poisson, Uniform
- Expectation, Variance, Standard Deviation, Covariance
- Maximum Likelihood Estimation (MLE)
- Maximum A Posteriori (MAP)
- Hypothesis testing, Confidence intervals
- Central Limit Theorem
- Information Theory basics: Entropy, Cross-Entropy, KL Divergence

**Practice:**
- Implement Bayes' Theorem for a spam classifier (manually)
- Compute MLE for Gaussian distribution parameters
- Simulate Central Limit Theorem with Python

**Resources:**
- Khan Academy — Statistics and Probability
- Book: "Think Stats" by Allen Downey (free online)
- Harvard STAT 110 — Probability (YouTube)

---

### 1.2 Programming Foundation

#### Python Mastery
- Data types, Control flow, Functions, OOP
- List comprehensions, Generators, Decorators
- File I/O, Exception handling
- Virtual environments and package management (pip, conda)

#### Essential Libraries
| Library | Purpose | Key Skills |
|---------|---------|------------|
| **NumPy** | Numerical computing | Array operations, Broadcasting, Vectorization |
| **Pandas** | Data manipulation | DataFrames, Groupby, Merge, Pivot, Time series |
| **Matplotlib** | Visualization | Line plots, Scatter, Histograms, Subplots |
| **Seaborn** | Statistical visualization | Heatmaps, Distribution plots, Pair plots |
| **Scikit-learn** | ML algorithms | Preprocessing, Model training, Evaluation |

**Practice:**
- Complete 50 NumPy exercises (search "100 NumPy exercises")
- Clean and analyze a real dataset with Pandas (Kaggle datasets)
- Create 10 different visualization types with Matplotlib/Seaborn

**Resources:**
- Python documentation (docs.python.org)
- "Python for Data Analysis" by Wes McKinney
- Real Python tutorials (realpython.com)

---

### 1.3 Data Fundamentals

#### Data Preprocessing
- Handling missing values: Imputation strategies (mean, median, mode, KNN, MICE)
- Encoding categorical variables: One-Hot, Label, Target, Ordinal encoding
- Feature scaling: StandardScaler, MinMaxScaler, RobustScaler
- Outlier detection: IQR, Z-score, Isolation Forest
- Data splitting: Train/Validation/Test, Stratified splits

#### Exploratory Data Analysis (EDA)
- Univariate analysis: Distributions, Skewness, Kurtosis
- Bivariate analysis: Correlation matrices, Scatter plots
- Multivariate analysis: Pair plots, Dimensionality reduction for visualization
- Feature importance and selection methods

#### Feature Engineering
- Creating new features from domain knowledge
- Polynomial features
- Binning and discretization
- Date/Time feature extraction
- Text feature extraction (Bag of Words, TF-IDF)
- Interaction features

**Practice:**
- Complete an end-to-end EDA on Titanic dataset
- Feature engineer the House Prices dataset (Kaggle)
- Build a preprocessing pipeline with Scikit-learn

---

## Phase 2: Classical Machine Learning (Months 3-6)

### 2.1 Supervised Learning

#### Regression Algorithms

**Linear Regression**
- Simple and Multiple Linear Regression
- Ordinary Least Squares (OLS) — closed-form solution
- Gradient Descent implementation
- Cost function: Mean Squared Error (MSE)
- Assumptions: Linearity, Independence, Homoscedasticity, Normality
- Regularization: Ridge (L2), Lasso (L1), Elastic Net
- Bias-Variance tradeoff

**Practice:**
- Implement Linear Regression from scratch (NumPy only)
- Compare your implementation with Scikit-learn
- Implement Ridge and Lasso from scratch
- Analyze residuals and verify OLS assumptions

**Polynomial Regression**
- Overfitting with high-degree polynomials
- Cross-validation to select degree
- Regularized polynomial regression

---

**Classification Algorithms**

**Logistic Regression**
- Sigmoid function and decision boundary
- Log-loss / Binary Cross-Entropy
- Gradient descent for logistic regression
- Multi-class: One-vs-Rest, Softmax
- Regularization in logistic regression

**Practice:**
- Implement Logistic Regression from scratch
- Build a binary classifier for the Breast Cancer dataset
- Visualize decision boundaries in 2D

**K-Nearest Neighbors (KNN)**
- Distance metrics: Euclidean, Manhattan, Minkowski, Cosine
- Choosing K: Elbow method, Cross-validation
- Curse of dimensionality
- Weighted KNN
- KD-Trees and Ball Trees for efficient search

**Decision Trees**
- Splitting criteria: Gini Impurity, Entropy (Information Gain), MSE
- Tree construction: ID3, C4.5, CART algorithms
- Pruning: Pre-pruning (max_depth, min_samples) vs Post-pruning
- Feature importance from trees
- Handling categorical and numerical features

**Practice:**
- Implement a Decision Tree from scratch (at least Gini-based)
- Visualize the tree using graphviz
- Experiment with different pruning parameters

**Support Vector Machines (SVM)**
- Maximum margin classifier intuition
- Hard margin vs Soft margin (C parameter)
- Kernel trick: Linear, Polynomial, RBF, Sigmoid
- Support vectors and dual formulation
- SVM for regression (SVR)
- Multi-class SVM strategies

**Naive Bayes**
- Bayes' Theorem application
- Gaussian Naive Bayes
- Multinomial Naive Bayes (text classification)
- Bernoulli Naive Bayes
- Laplace smoothing
- Independence assumption — when it breaks

---

#### Ensemble Methods

**Bagging (Bootstrap Aggregating)**
- Random Forest: feature randomness + bootstrap samples
- Feature importance: Gini importance, Permutation importance
- Out-of-Bag (OOB) error estimation
- Hyperparameters: n_estimators, max_depth, max_features, min_samples_split

**Boosting**
- AdaBoost: sample weight adjustment
- Gradient Boosting Machines (GBM): sequential residual fitting
- XGBoost: regularized gradient boosting, histogram-based splitting
- LightGBM: leaf-wise growth, categorical feature support
- CatBoost: ordered boosting, native categorical handling

**Stacking**
- Meta-learner concept
- Cross-validated stacking
- Blending vs Stacking

**Practice:**
- Build a Random Forest from scratch using Decision Trees
- Compare XGBoost, LightGBM, CatBoost on a Kaggle competition
- Implement a stacking ensemble with Scikit-learn

---

### 2.2 Unsupervised Learning

#### Clustering
- K-Means: initialization (K-Means++), convergence, elbow method
- Hierarchical Clustering: Agglomerative (single/complete/average linkage), Dendrograms
- DBSCAN: density-based, eps and min_samples, handling noise
- Gaussian Mixture Models (GMM): soft clustering, EM algorithm
- Evaluation: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index

**Practice:**
- Implement K-Means from scratch
- Customer segmentation project with real data
- Compare clustering algorithms on different data shapes (moons, circles, blobs)

#### Dimensionality Reduction
- PCA: variance explained, scree plot, choosing components
- t-SNE: perplexity parameter, visualization only (not for feature reduction)
- UMAP: preserves global structure better than t-SNE
- Linear Discriminant Analysis (LDA): supervised dimensionality reduction
- Autoencoders (preview of deep learning)

#### Anomaly Detection
- Statistical methods: Z-score, IQR
- Isolation Forest
- One-Class SVM
- Local Outlier Factor (LOF)
- Autoencoders for anomaly detection

---

### 2.3 Model Evaluation & Selection

#### Metrics

| Task | Metric | When to Use |
|------|--------|-------------|
| **Classification** | Accuracy | Balanced classes |
| | Precision | Cost of false positives is high |
| | Recall (Sensitivity) | Cost of false negatives is high |
| | F1-Score | Balance precision and recall |
| | ROC-AUC | Overall model discrimination |
| | PR-AUC | Imbalanced datasets |
| | Log-Loss | Probabilistic predictions |
| | Cohen's Kappa | Agreement beyond chance |
| **Regression** | MSE / RMSE | Penalize large errors |
| | MAE | Robust to outliers |
| | R-squared | Proportion of variance explained |
| | MAPE | Percentage-based interpretation |
| **Clustering** | Silhouette Score | Cluster cohesion and separation |
| | ARI / NMI | When ground truth is available |

#### Validation Strategies
- K-Fold Cross-Validation
- Stratified K-Fold (for imbalanced data)
- Leave-One-Out Cross-Validation (LOOCV)
- Time Series Split (for temporal data)
- Nested Cross-Validation (for hyperparameter tuning)

#### Hyperparameter Tuning
- Grid Search
- Random Search (often more efficient than Grid)
- Bayesian Optimization (Optuna, Hyperopt)
- Early stopping

#### Handling Imbalanced Data
- Oversampling: SMOTE, ADASYN
- Undersampling: Random, Tomek Links, NearMiss
- Class weights
- Threshold tuning
- Cost-sensitive learning

**Practice:**
- Build a complete ML pipeline with cross-validation and hyperparameter tuning
- Handle an imbalanced dataset (fraud detection or medical diagnosis)
- Create a model comparison report with multiple metrics

---

## Phase 3: Deep Learning (Months 6-10)

### 3.1 Neural Network Fundamentals

#### Architecture Basics
- Perceptron and Multi-Layer Perceptron (MLP)
- Neurons, Weights, Biases
- Activation functions: Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, GELU, Swish, Mish
- Forward propagation (step-by-step computation)
- Loss functions: MSE, Cross-Entropy, Binary Cross-Entropy, Huber Loss

#### Backpropagation
- Chain rule applied to neural networks
- Computational graphs
- Gradient flow through layers
- Vanishing and Exploding gradient problems
- Gradient clipping

#### Optimization
- Stochastic Gradient Descent (SGD)
- SGD with Momentum
- Nesterov Accelerated Gradient
- AdaGrad: adaptive learning rates
- RMSProp: moving average of squared gradients
- Adam: combination of Momentum + RMSProp
- AdamW: Adam with weight decay
- Learning rate schedules: Step decay, Cosine annealing, Warmup, OneCycleLR

#### Regularization
- L1 and L2 regularization (weight decay)
- Dropout: training vs inference behavior
- Batch Normalization: internal covariate shift
- Layer Normalization
- Data Augmentation
- Early Stopping
- Label Smoothing

**Practice:**
- Implement a neural network from scratch (forward pass + backpropagation) using only NumPy
- Train it on MNIST and achieve >95% accuracy
- Implement different optimizers from scratch
- Visualize loss landscapes

**Resources:**
- 3Blue1Brown — "Neural Networks" series
- Stanford CS231n (Convolutional Neural Networks for Visual Recognition)
- Book: "Deep Learning" by Goodfellow, Bengio, Courville (deeplearningbook.org)

---

### 3.2 Deep Learning Frameworks

#### PyTorch (Recommended Primary Framework)
- Tensors and autograd
- `nn.Module`, `nn.Sequential`
- Custom datasets and DataLoaders
- Training loop: forward, loss, backward, optimizer step
- GPU training with `.to(device)`
- Model saving and loading (`state_dict`)
- TorchVision, TorchText, TorchAudio
- Mixed precision training (`torch.cuda.amp`)
- Distributed training basics

#### TensorFlow / Keras (Secondary)
- Keras Sequential and Functional API
- `tf.data` pipeline
- TensorBoard for visualization
- `tf.GradientTape` for custom training loops
- SavedModel format, TFLite for deployment

**Practice:**
- Reimplement your NumPy neural network in PyTorch
- Build a custom Dataset and DataLoader
- Train on CIFAR-10 with GPU acceleration
- Use TensorBoard/Weights & Biases for experiment tracking

---

### 3.3 Convolutional Neural Networks (CNNs)

#### Core Concepts
- Convolution operation: filters, stride, padding (same/valid)
- Pooling: Max pooling, Average pooling, Global Average Pooling
- Receptive field and how it grows with depth
- Parameter sharing and translation invariance/equivariance
- 1x1 convolutions (channel mixing)
- Depthwise separable convolutions
- Dilated (atrous) convolutions
- Deformable convolutions

#### Landmark Architectures (study in chronological order)
| Architecture | Year | Key Innovation |
|-------------|------|----------------|
| **LeNet-5** | 1998 | Pioneered CNN for digit recognition |
| **AlexNet** | 2012 | Deep CNN + ReLU + Dropout + GPU training |
| **VGGNet** | 2014 | Very deep (16-19 layers) with small 3x3 filters |
| **GoogLeNet/Inception** | 2014 | Inception module (parallel paths) |
| **ResNet** | 2015 | Skip connections, enabling 100+ layers |
| **DenseNet** | 2017 | Dense connections between all layers |
| **EfficientNet** | 2019 | Compound scaling (depth, width, resolution) |
| **ConvNeXt** | 2022 | Modernized ConvNet competing with Transformers |

#### Applications
- Image Classification
- Object Detection: YOLO family, SSD, Faster R-CNN, DETR
- Semantic Segmentation: U-Net, DeepLab, FCN
- Instance Segmentation: Mask R-CNN
- Image Generation (preview for GANs section)

**Practice:**
- Implement a CNN from scratch in PyTorch for CIFAR-10
- Fine-tune a pretrained ResNet on a custom dataset
- Build an object detection system using YOLOv8
- Implement U-Net for medical image segmentation

---

### 3.4 Recurrent Neural Networks (RNNs)

#### Core Concepts
- Vanilla RNN: unfolding in time, hidden state
- Vanishing gradient problem in RNNs
- LSTM: forget gate, input gate, output gate, cell state
- GRU: simplified gating (reset and update gates)
- Bidirectional RNNs
- Deep RNNs (stacked layers)
- Teacher forcing
- Beam search for decoding

#### Sequence-to-Sequence (Seq2Seq)
- Encoder-Decoder architecture
- Attention mechanism (Bahdanau, Luong)
- Applications: Machine Translation, Text Summarization

**Practice:**
- Implement a character-level RNN text generator from scratch
- Build a sentiment analysis model with LSTM
- Implement Seq2Seq with attention for translation

**Note:** While RNNs are largely superseded by Transformers, understanding them is essential for building intuition about sequence modeling.

---

### 3.5 Transformers & Attention (Critical Section)

#### Attention Mechanism
- Scaled Dot-Product Attention
- Query, Key, Value intuition
- Multi-Head Attention: parallel attention with different learned projections
- Self-Attention vs Cross-Attention

#### Transformer Architecture ("Attention Is All You Need")
- Encoder-Decoder structure
- Positional Encoding (sinusoidal, learned, RoPE, ALiBi)
- Layer Normalization placement (Pre-LN vs Post-LN)
- Feed-Forward Network (FFN)
- Residual connections
- Masked attention for autoregressive generation

#### Transformer Variants

**Encoder-only (for understanding/classification):**
- BERT: Masked Language Modeling + Next Sentence Prediction
- RoBERTa: optimized BERT training
- DeBERTa: disentangled attention
- ELECTRA: replaced token detection

**Decoder-only (for generation):**
- GPT series: autoregressive language modeling
- LLaMA / LLaMA 2 / LLaMA 3
- Mistral / Mixtral (Mixture of Experts)

**Encoder-Decoder (for sequence-to-sequence):**
- T5: text-to-text framework
- BART: denoising autoencoder

#### Modern Efficiency Techniques
- Flash Attention: IO-aware exact attention
- KV-Cache for inference
- Grouped-Query Attention (GQA)
- Sliding Window Attention
- Mixture of Experts (MoE)
- Quantization: INT8, INT4, GPTQ, AWQ, GGUF
- Knowledge Distillation

**Practice:**
- Implement a Transformer from scratch in PyTorch (following "Attention Is All You Need")
- Fine-tune BERT for text classification (using HuggingFace)
- Implement Multi-Head Attention from scratch
- Build a simple GPT-style language model on a small corpus

**Resources:**
- "Attention Is All You Need" paper (Vaswani et al., 2017)
- "The Illustrated Transformer" by Jay Alammar
- Andrej Karpathy — "Let's build GPT from scratch" (YouTube)
- HuggingFace Transformers documentation

---

### 3.6 Transfer Learning & Fine-Tuning

#### Concepts
- Feature extraction vs Fine-tuning
- Freezing and unfreezing layers
- Learning rate strategies: discriminative learning rates, gradual unfreezing
- Domain adaptation

#### For Computer Vision
- Pretrained models on ImageNet (ResNet, EfficientNet, ViT)
- Fine-tuning strategies for different dataset sizes

#### For NLP
- Pretrained language models (BERT, GPT, T5)
- HuggingFace ecosystem: Transformers, Datasets, Tokenizers, Accelerate
- Task-specific heads

#### Parameter-Efficient Fine-Tuning (PEFT)
- LoRA (Low-Rank Adaptation)
- QLoRA (Quantized LoRA)
- Prefix Tuning
- Prompt Tuning
- Adapters

**Practice:**
- Fine-tune a pretrained model on a custom image dataset (<1000 images)
- Fine-tune BERT for named entity recognition (NER)
- Apply LoRA to fine-tune a large language model with limited GPU

---

## Phase 4: Specialized Domains (Months 10-14)

### 4.1 Natural Language Processing (NLP)

#### Text Preprocessing
- Tokenization: Word, Subword (BPE, WordPiece, SentencePiece, Unigram)
- Stemming and Lemmatization
- Stop word removal
- Text normalization

#### Classical NLP
- Bag of Words, TF-IDF
- Word Embeddings: Word2Vec (Skip-gram, CBOW), GloVe, FastText
- Named Entity Recognition (NER)
- Part-of-Speech (POS) Tagging
- Dependency Parsing

#### Modern NLP with Transformers
- Text Classification and Sentiment Analysis
- Question Answering (extractive and generative)
- Text Summarization (extractive and abstractive)
- Machine Translation
- Text Generation
- Semantic Similarity and Sentence Embeddings (Sentence-BERT)

#### Large Language Models (LLMs)
- Architecture deep dive: GPT, LLaMA, Mistral
- Tokenization for LLMs
- Prompting strategies: Zero-shot, Few-shot, Chain-of-Thought
- Retrieval-Augmented Generation (RAG)
- Fine-tuning LLMs: Instruction tuning, RLHF, DPO
- LLM evaluation: Perplexity, BLEU, ROUGE, Human evaluation
- Hallucination mitigation
- Tool use and function calling
- Agent frameworks: ReAct, AutoGPT patterns

**Practice:**
- Build a sentiment analysis pipeline from scratch
- Implement Word2Vec (Skip-gram) from scratch
- Build a RAG system with LangChain + vector database
- Fine-tune an LLM with LoRA on custom instruction data
- Build a chatbot with tool-use capabilities

---

### 4.2 Computer Vision (Advanced)

#### Advanced Topics
- Vision Transformers (ViT): patch embedding, position embedding
- CLIP: contrastive learning of image-text pairs
- Self-supervised learning: SimCLR, BYOL, DINO, MAE
- Video understanding: 3D CNNs, Video Transformers

#### Generative Models for Vision
- Variational Autoencoders (VAE)
- Generative Adversarial Networks (GANs): Generator, Discriminator, Training dynamics
  - DCGAN, StyleGAN, CycleGAN, Pix2Pix
  - Mode collapse, Training instability
- Diffusion Models: Forward process, Reverse process, DDPM, DDIM
  - Stable Diffusion architecture
  - Classifier-free guidance
  - ControlNet, IP-Adapter
  - Latent diffusion models

**Practice:**
- Implement a VAE for image generation
- Train a GAN on a face dataset
- Use Stable Diffusion with custom fine-tuning (DreamBooth/LoRA)
- Build an image search engine using CLIP embeddings

---

### 4.3 Reinforcement Learning (RL)

#### Fundamentals
- Markov Decision Process (MDP)
- States, Actions, Rewards, Policy, Value Function
- Discount factor (gamma)
- Exploration vs Exploitation: epsilon-greedy, UCB, Thompson Sampling
- Bellman Equations

#### Algorithms
- **Model-Free:**
  - Q-Learning (tabular)
  - Deep Q-Network (DQN): experience replay, target network
  - SARSA
  - Policy Gradient: REINFORCE
  - Actor-Critic: A2C, A3C
  - Proximal Policy Optimization (PPO)
  - Soft Actor-Critic (SAC)
- **Model-Based:**
  - Dyna-Q
  - World Models
  - MuZero

#### Modern RL Applications
- RLHF (Reinforcement Learning from Human Feedback) for LLMs
- DPO (Direct Preference Optimization)
- Game playing: Atari, Go, Chess
- Robotics control
- Reward modeling

**Practice:**
- Implement Q-Learning for a grid world from scratch
- Train DQN on CartPole (OpenAI Gymnasium)
- Implement PPO and train on a continuous control task
- Understand RLHF by studying the InstructGPT paper

**Resources:**
- Book: "Reinforcement Learning: An Introduction" by Sutton & Barto (free online)
- David Silver's RL course (YouTube)
- Spinning Up in Deep Learning RL (OpenAI)

---

### 4.4 Graph Neural Networks (GNNs)

#### Concepts
- Graph representation: adjacency matrix, edge list
- Message passing framework
- Graph Convolutional Networks (GCN)
- GraphSAGE: inductive learning on graphs
- Graph Attention Networks (GAT)
- Graph Isomorphism Network (GIN)

#### Applications
- Node classification
- Link prediction
- Graph classification
- Molecular property prediction
- Social network analysis
- Recommendation systems

**Practice:**
- Implement GCN from scratch
- Node classification on Cora dataset using PyTorch Geometric
- Molecular property prediction using GNNs

---

### 4.5 Time Series & Tabular Data

#### Time Series
- ARIMA, SARIMA
- Prophet (Facebook/Meta)
- Temporal Convolutional Networks (TCN)
- Temporal Fusion Transformers
- N-BEATS, N-HiTS
- PatchTST, TimesFM

#### Tabular Data (Deep Learning)
- TabNet
- FT-Transformer
- Why gradient boosting still beats deep learning on tabular data
- When to use deep learning vs XGBoost/LightGBM

---

## Phase 5: MLOps & Production (Months 14-17)

### 5.1 Experiment Tracking & Versioning
- MLflow: experiment tracking, model registry, deployment
- Weights & Biases (W&B): experiment visualization, hyperparameter sweeps
- DVC (Data Version Control): data and model versioning
- Git for ML projects: `.gitignore` for data, model checkpoints

### 5.2 Model Deployment
- REST API serving: FastAPI, Flask
- Model serialization: ONNX, TorchScript, SavedModel
- Containerization: Docker for ML
- Kubernetes for scaling
- Serverless deployment: AWS Lambda, Google Cloud Functions
- Edge deployment: TensorFlow Lite, ONNX Runtime, CoreML

### 5.3 Model Serving & Inference
- Batch vs Real-time inference
- Model optimization: Quantization (INT8/INT4), Pruning, Knowledge Distillation
- TensorRT for GPU inference optimization
- vLLM for LLM serving
- Triton Inference Server

### 5.4 ML Pipeline Orchestration
- Apache Airflow
- Kubeflow
- MLflow Pipelines
- Feature Stores: Feast, Tecton

### 5.5 Monitoring & Maintenance
- Data drift detection
- Model performance monitoring
- A/B testing for models
- Retraining strategies
- Concept drift handling

**Practice:**
- Deploy a model as a REST API with FastAPI + Docker
- Set up MLflow for experiment tracking
- Build an end-to-end ML pipeline with automated retraining
- Implement data drift detection on a production model

---

## Phase 6: Advanced & Research Topics (Months 17-20+)

### 6.1 Multi-Modal AI
- Vision-Language Models: CLIP, BLIP, LLaVA, GPT-4V
- Text-to-Image: Stable Diffusion, DALL-E, Midjourney architectures
- Text-to-Video: Sora-like architectures
- Text-to-Audio: MusicGen, AudioLM
- Multi-modal embeddings and fusion strategies

### 6.2 Self-Supervised & Contrastive Learning
- Contrastive learning: SimCLR, MoCo, CLIP
- Masked image modeling: MAE, BEiT
- Masked language modeling: BERT-style pretraining
- BYOL, DINO, DINOv2
- Joint embedding architectures

### 6.3 AI Agents & Tool Use
- ReAct framework
- Planning and reasoning in LLMs
- Tool use and function calling
- Multi-agent systems
- Memory and retrieval for agents
- Code generation agents

### 6.4 Responsible AI
- Bias and Fairness: detecting and mitigating bias
- Explainability: SHAP, LIME, Attention visualization, Grad-CAM
- Privacy: Federated Learning, Differential Privacy
- Safety: Red teaming, Adversarial attacks, Robustness
- AI alignment: RLHF, Constitutional AI
- Regulatory landscape: EU AI Act, NIST AI Risk Management

### 6.5 Emerging Research Areas
- State Space Models: Mamba, S4
- Mixture of Experts (MoE) at scale
- Neural Architecture Search (NAS)
- Neuro-symbolic AI
- Continual/Lifelong Learning
- Few-shot and Zero-shot Learning
- Test-Time Compute scaling
- Reasoning models (o1-style)

---

## Recommended Project Portfolio

Build these projects progressively to demonstrate mastery:

### Beginner Projects
1. **House Price Predictor** — Linear Regression, Feature Engineering, EDA
2. **Spam Email Classifier** — Naive Bayes, TF-IDF, Evaluation metrics
3. **Customer Segmentation** — K-Means, PCA, Visualization
4. **Movie Recommendation System** — Collaborative filtering, Content-based

### Intermediate Projects
5. **Image Classifier** — CNN (PyTorch), Transfer Learning, Data Augmentation
6. **Sentiment Analysis Pipeline** — BERT Fine-tuning, HuggingFace, Deployment
7. **Object Detection System** — YOLO, Real-time inference, Video processing
8. **Time Series Forecaster** — Stock/Weather prediction, ARIMA + Deep Learning

### Advanced Projects
9. **RAG-based Q&A System** — LLM, Vector DB (ChromaDB/Pinecone), LangChain
10. **Custom LLM Fine-tuning** — LoRA/QLoRA, Instruction tuning, Evaluation
11. **Multi-modal Search Engine** — CLIP embeddings, Image + Text search
12. **End-to-End MLOps Pipeline** — Training, Deployment, Monitoring, Auto-retraining

### Research-Level Projects
13. **Implement a Paper** — Reproduce results from a recent ML paper
14. **Novel Architecture Experiment** — Modify a Transformer variant, publish findings
15. **AI Agent System** — Multi-tool agent with planning, memory, and reasoning

---

## Daily Study Plan Template

| Time Block | Activity | Duration |
|-----------|----------|----------|
| Morning | Theory (Math/Concepts) | 1-2 hours |
| Midday | Coding Practice | 2-3 hours |
| Afternoon | Paper Reading or Course Videos | 1 hour |
| Evening | Project Work | 1-2 hours |
| Weekly | Kaggle Competition or Blog Writing | 3-4 hours |

---

## Key Resources Summary

### Courses
| Course | Platform | Level |
|--------|----------|-------|
| Machine Learning Specialization | Coursera (Andrew Ng) | Beginner |
| Deep Learning Specialization | Coursera (Andrew Ng) | Intermediate |
| CS231n (Vision) | Stanford (YouTube) | Intermediate |
| CS224n (NLP) | Stanford (YouTube) | Intermediate |
| CS285 (RL) | UC Berkeley (YouTube) | Advanced |
| Fast.ai Practical Deep Learning | fast.ai | Beginner-Intermediate |
| Full Stack Deep Learning | FSDL | Advanced |

### Books
| Book | Author | Focus |
|------|--------|-------|
| Hands-On ML with Scikit-Learn, Keras & TF | Aurelien Geron | Practical ML |
| Deep Learning | Goodfellow, Bengio, Courville | Theory |
| Pattern Recognition and ML | Christopher Bishop | Mathematical ML |
| Speech and Language Processing | Jurafsky & Martin | NLP |
| Reinforcement Learning | Sutton & Barto | RL |
| Designing ML Systems | Chip Huyen | MLOps |

### Stay Current
- **arXiv** (arxiv.org) — Latest research papers
- **Papers with Code** (paperswithcode.com) — Papers + implementations + benchmarks
- **Distill.pub** — Beautiful ML explanations (archived but valuable)
- **The Batch** (deeplearning.ai) — Weekly AI news by Andrew Ng
- **Yannic Kilcher / Two Minute Papers** — Paper explanations (YouTube)
- **HuggingFace Blog** — Latest in NLP and open-source AI

---

## Milestones & Self-Assessment

### After Phase 1 (Foundation)
- [ ] Can implement matrix operations and gradient descent from scratch
- [ ] Comfortable with Python, NumPy, Pandas, Matplotlib
- [ ] Can perform end-to-end EDA on any dataset

### After Phase 2 (Classical ML)
- [ ] Can explain and implement 10+ ML algorithms from scratch
- [ ] Understand bias-variance tradeoff intuitively
- [ ] Can build a complete ML pipeline with cross-validation and tuning
- [ ] Can score in top 30% on a Kaggle competition

### After Phase 3 (Deep Learning)
- [ ] Can implement a neural network and Transformer from scratch
- [ ] Comfortable with PyTorch for any architecture
- [ ] Can fine-tune pretrained models for custom tasks
- [ ] Understand attention mechanism deeply

### After Phase 4 (Specialization)
- [ ] Can build production-quality NLP/CV/RL systems
- [ ] Can read and understand recent ML papers
- [ ] Have 3+ substantial projects in portfolio
- [ ] Can explain LLMs, diffusion models, and modern architectures

### After Phase 5 (MLOps)
- [ ] Can deploy models to production with monitoring
- [ ] Can build automated ML pipelines
- [ ] Understand scalability and performance optimization

### After Phase 6 (Advanced)
- [ ] Can reproduce results from research papers
- [ ] Contribute to open-source ML projects
- [ ] Can design novel solutions for unseen problems
- [ ] Can mentor others in ML

---

*This roadmap is designed for approximately 18-20 months of dedicated study (4-6 hours/day). Adjust timelines based on your prior experience and available time. The key to mastery is consistent practice — build something every week.*
