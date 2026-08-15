
````markdown
# 🧠 ANN Profitability Classifier — Superstore Dataset

> **Can an AI predict if a sale will be profitable?** — Yes. With a deep neural network, we do exactly that.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-Sequential-red?style=for-the-badge&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-Preprocessing-green?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge&logo=checkmarx&logoColor=white"/>
</p>

---

## 🎯 What Does This Model Do?

It reads Superstore sales data and **predicts whether a transaction will be profitable or not** — a classic **Binary Classification** problem solved using an **Artificial Neural Network (ANN)**.

| Target | Meaning |
|--------|---------|
| `1` ✅ | Profitable (`Profit > 0`) |
| `0` ❌ | Not Profitable (`Profit ≤ 0`) |

---

## 🔁 Pipeline Flowchart

```
📂 Load Data (Superstore.csv)
         │
         ▼
🏷️  Feature Engineering
    → Create 'Is_Profitable' column
    → (Profit > 0) = 1 else 0
         │
         ▼
🔢 Select Numeric Features Only
    → Drop 'Profit' & 'Is_Profitable'
    → X = numeric columns only
         │
         ▼
✂️  Train / Test Split
    → 80% Train | 20% Test
    → stratify=y | random_state=42
         │
         ▼
⚖️  Feature Scaling
    → StandardScaler
    → fit on Train → transform both
         │
         ▼
🧠 ANN Model (Sequential)
    → Dense(64, ReLU)
    → Dropout(0.2)
    → Dense(32, ReLU)
    → Dropout(0.2)
    → Dense(16, ReLU)
    → Dense(1, Sigmoid) ← Output
         │
         ▼
⚙️  Compile
    → Optimizer : Adam
    → Loss      : Binary Crossentropy
    → Metric    : Accuracy
         │
         ▼
🚀 Train Model
    → Epochs     : 20
    → Batch Size : 32
    → Val Split  : 20%
    → EarlyStopping (patience=15)
         │
         ▼
📊 Evaluate on Test Set
    → Print Test Accuracy %
```

---

## 🏗️ ANN Architecture

```
Input Layer   →  [ Numeric Features ]
                        │
              ┌─────────▼──────────┐
              │   Dense(64, ReLU)  │  ← Hidden Layer 1
              └─────────┬──────────┘
                        │  Dropout(0.2)
              ┌─────────▼──────────┐
              │   Dense(32, ReLU)  │  ← Hidden Layer 2
              └─────────┬──────────┘
                        │  Dropout(0.2)
              ┌─────────▼──────────┐
              │   Dense(16, ReLU)  │  ← Hidden Layer 3
              └─────────┬──────────┘
                        │
              ┌─────────▼──────────┐
              │  Dense(1, Sigmoid) │  ← Output Layer
              └─────────┬──────────┘
                        │
               [ 0 = Loss | 1 = Profit ]
```

---

## ⚙️ Model Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | `Adam` |
| Loss Function | `Binary Crossentropy` |
| Activation (Hidden) | `ReLU` |
| Activation (Output) | `Sigmoid` |
| Dropout Rate | `0.2` |
| Epochs | `20` |
| Batch Size | `32` |
| Validation Split | `20%` |
| Early Stopping Patience | `15` |
| Test Split | `20%` |

---

## 🧰 Tech Stack

```python libraries..
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
```

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/your-username/ann-superstore.git
cd ann-superstore

# 2. Install dependencies
pip install tensorflow scikit-learn pandas numpy

# 3. Add your dataset
# Place Superstore.csv in the project directory

# 4. Run the model
python ann_model.py
```

---

## 📈 Early Stopping — Smart Training

```
Epoch 1  → val_loss: 0.45 ✅ (best saved)
Epoch 2  → val_loss: 0.43 ✅ (best saved)
Epoch 3  → val_loss: 0.44 ⚠️
...
Epoch 17 → val_loss not improved for 15 epochs
              → ⛔ Training Stopped!
              → 🔁 Best weights restored
```

> Prevents overfitting by stopping when validation loss stops improving.

---

## 📁 Project Structure

```
📦 ann-superstore/
 ┣ 📄 ann_model.py        ← Main model script
 ┣ 📄 Superstore.csv      ← Input dataset
 ┣ 📄 README.md           ← You are here!
 ┗ 📄 requirements.txt    ← Python dependencies
```

---

## 📊 Expected Output

```
Epoch 1/20 — loss: 0.3263 — accuracy: 0.9387 — val_loss: 0.1975
...
Test Accuracy : 94.00%
```

---

## 📌 Key Highlights

- ✅ **No manual column selection** — auto selects numeric features
- ✅ **Stratified split** — balanced class distribution
- ✅ **Dropout layers** — reduces overfitting
- ✅ **EarlyStopping** — auto finds best epoch
- ✅ **StandardScaler** — normalized inputs for better convergence

---

## 👨‍💻 Author

> Built with 🔥 using TensorFlow + Keras
> Feel free to ⭐ the repo if it helped you!

---
