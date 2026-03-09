# 🖼️ CNN Image Classification – CIFAR-10

A Deep Learning project that builds a **Convolutional Neural Network (CNN)** to classify images from the CIFAR-10 dataset using TensorFlow and Keras.

---

## 📌 Project Overview

The CIFAR-10 dataset contains 60,000 color images across 10 classes. This project designs, trains, and evaluates a CNN architecture to accurately classify these images using deep learning techniques.

---

## 🎯 Objectives

- Build a CNN from scratch using TensorFlow/Keras
- Apply data augmentation to improve generalization
- Train using Adam optimizer on GPU-accelerated workflows
- Evaluate using accuracy and loss curves

---

## 🏷️ Classes

| Label | Class |
|-------|-------|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| TensorFlow / Keras | Deep learning framework |
| NumPy | Array operations |
| Matplotlib | Training visualization |

---

## 🧠 Model Architecture

```
Input (32x32x3)
    ↓
Conv2D (32 filters, 3x3, ReLU)
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3, ReLU)
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3, ReLU)
    ↓
MaxPooling2D (2x2)
    ↓
Flatten
    ↓
Dense (128, ReLU) + Dropout(0.5)
    ↓
Dense (10, Softmax) → Output
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **78%** |
| Optimizer | Adam |
| Epochs | 20 |
| Data Augmentation | Yes |

---

## 📁 Project Structure

```
cifar10-cnn/
│
├── cifar10_cnn.py       # CNN model training script
├── README.md            # Project documentation
└── requirements.txt     # Dependencies
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/RAHULCHARAN31/cifar10-cnn.git
cd cifar10-cnn

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the project
python cifar10_cnn.py
```

> **Note:** Dataset downloads automatically via Keras. GPU recommended for faster training.

---

## 👤 Author

**Rahul Charan Erigirala**
- LinkedIn: [linkedin.com/in/rahulcharan46](https://linkedin.com/in/rahulcharan46)
- GitHub: [github.com/RAHULCHARAN31](https://github.com/RAHULCHARAN31)
- Email: rahulcharan6667@gmail.com
