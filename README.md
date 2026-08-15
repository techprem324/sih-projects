# 🧠 ANN-Based Profitability Prediction

An **Artificial Neural Network (ANN)** model that predicts whether a Superstore transaction is **Profitable or Not Profitable** using numerical business features.

## 🚀 Model Workflow

```text
Superstore Dataset
        ↓
Data Loading & Exploration
        ↓
Create Target
(Is_Profitable)
        ↓
Select Numerical Features
        ↓
Train / Test Split
        ↓
Feature Scaling
(StandardScaler)
        ↓
┌──────────────────────┐
│      ANN Model       │
│ Dense(64) + ReLU     │
│ Dropout(20%)         │
│ Dense(32) + ReLU     │
│ Dropout(20%)         │
│ Dense(16) + ReLU     │
│ Dense(1) + Sigmoid   │
└──────────────────────┘
        ↓
Binary Classification
        ↓
Model Training
(Adam + Early Stopping)
        ↓
Test Evaluation
        ↓
📊 Accuracy (%)
```

## ⚙️ Technologies

* Python
* NumPy
* Pandas
* Scikit-learn
* TensorFlow / Keras

## 🎯 Target

```text
Profit > 0  →  1 (Profitable)
Profit ≤ 0  →  0 (Not Profitable)
```

## 📌 Model Configuration

| Component      | Configuration             |
| -------------- | ------------------------- |
| Model          | Artificial Neural Network |
| Task           | Binary Classification     |
| Hidden Layers  | 64 → 32 → 16              |
| Activation     | ReLU                      |
| Output         | Sigmoid                   |
| Optimizer      | Adam                      |
| Loss           | Binary Crossentropy       |
| Dropout        | 20%                       |
| Batch Size     | 32                        |
| Epochs         | 20                        |
| Early Stopping | Yes                       |

## 📈 Evaluation

The trained model is evaluated on unseen test data and the final **classification accuracy** is displayed as a percentage.

```python
Test Accuracy : XX.XX%
```

## 📁 Dataset

The model uses the **Superstore.csv** dataset containing sales and business-related information.

## 👨‍💻 Project

```colab link
https://colab.research.google.com/drive/1JnY3WszNcOnJyW3zWW8gJxjx8K71dv60?usp=sharing
```
