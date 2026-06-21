# AI-Based-Diabetic-Retinopathy-Detection-System-

<div align="center">

# 👁️ Diabetic Retinopathy Detection System
### 🚀 Deep Learning Based Retinal Disease Classification using CNN

<img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/PyTorch-DeepLearning-red?style=for-the-badge&logo=pytorch">
<img src="https://img.shields.io/badge/Streamlit-WebApp-ff4b4b?style=for-the-badge&logo=streamlit">
<img src="https://img.shields.io/badge/Accuracy-92.55%25-success?style=for-the-badge">

---

### 🎓 Final Year Project

**Department of Computer Science & Engineering**

**Dr. B. C. Roy Engineering College**

---

</div>

# 📌 Overview

Diabetic Retinopathy (DR) is one of the leading causes of blindness among diabetic patients. Early detection can significantly reduce vision loss.

This project presents an AI-powered image classification system that automatically detects **Diabetic Retinopathy (DR)** from retinal fundus images using **Convolutional Neural Networks (CNN)**.

The system also provides an interactive **Streamlit Web Application** for real-time prediction.

---

# ✨ Features

✅ Deep Learning based CNN model

✅ Automatic Retina Image Classification

✅ Binary Classification (DR / No_DR)

✅ Image Preprocessing & Data Augmentation

✅ Early Stopping Implementation

✅ Learning Rate Scheduler

✅ Confusion Matrix Generation

✅ Classification Report

✅ Training & Validation Accuracy Graphs

✅ Streamlit Web Interface

---

# 🛠 Technologies Used

| Technology | Purpose |
|---------------|----------------------------|
| Python | Programming Language |
| PyTorch | Deep Learning Framework |
| TorchVision | Dataset & Transformations |
| NumPy | Numerical Computing |
| Matplotlib | Visualization |
| Seaborn | Graph Plotting |
| Scikit-Learn | Evaluation Metrics |
| Streamlit | Web Deployment |

---

# 📂 Project Structure

```
Diagnosis_of_Diabetic_Retinopathy/
│
├── train/
│   ├── DR/
│   └── No_DR/
│
├── best_model.pt
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── images/
```

---

# 🧠 CNN Architecture

```
Input Image (224×224×3)
          │
          ▼
   Convolution Layer 1
          │
        ReLU
          │
     Max Pooling
          │
          ▼
   Convolution Layer 2
          │
        ReLU
          │
     Max Pooling
          │
          ▼
   Convolution Layer 3
          │
        ReLU
          │
     Max Pooling
          │
          ▼
      Flatten Layer
          │
          ▼
 Fully Connected Layer
          │
       Dropout
          │
          ▼
 Output Layer (DR / No_DR)
```

---

# 📊 Dataset

**Classes**

```
DR
No_DR
```

**Image Size**

```
224 × 224 × 3
```

**Preprocessing**

- Resize
- Random Horizontal Flip
- Random Vertical Flip
- Random Rotation
- Color Jitter
- Tensor Conversion

---

# 📈 Model Performance

| Parameter | Value |
|-------------------------|----------------|
| Model | CNN |
| Training Accuracy | **93.25%** |
| Validation Accuracy | **92.55%** |
| Validation Loss | **0.1694** |
| Classes | 2 |
| Input Size | 224×224×3 |

---

# 📋 Classification Report

| Class | Precision | Recall | F1-Score |
|------------|------------|------------|------------|
| DR | 0.91 | 0.94 | 0.93 |
| No_DR | 0.94 | 0.90 | 0.92 |

**Overall Accuracy:** **92%**

---

# 🔄 Workflow

```
Retina Image
      │
      ▼
Image Preprocessing
      │
      ▼
Data Augmentation
      │
      ▼
CNN Model
      │
      ▼
Prediction
      │
      ▼
DR / No_DR
```

---

# 🌐 Streamlit Web App

The project includes a user-friendly web interface.

### User can:

- Enter Name
- Enter Age
- Upload Retina Image
- Get Instant Prediction
- View DR / No_DR Result

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Diabetic-Retinopathy-Detection.git
```

Go to project directory

```bash
cd Diabetic-Retinopathy-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Training

```bash
python train_model.py
```

---

# ▶️ Run Streamlit App

```bash
streamlit run app.py
```

---

# 📸 Sample Output

```
Input Retina Image

↓

CNN Prediction

↓

✅ No Diabetic Retinopathy

OR

⚠️ Diabetic Retinopathy Detected
```

---

# 🚀 Future Scope

- Multi-class DR Detection
- Transfer Learning (ResNet, EfficientNet)
- Cloud Deployment
- Mobile Application
- Hospital Integration
- Explainable AI (Grad-CAM)

---

# 👨‍💻 Team Members

| Name | Roll Number |
|----------------|----------------|
| Ankita Konar | 12000122067 |
| Sayan Mondal | 12000122066 |
| Ramkrishna Modak | 12000122044 |

---

# 👩‍🏫 Guide

**Dr. Deepa Naik**

Assistant Professor

---

# ⭐ Support

If you found this project useful,

⭐ Star this repository

🍴 Fork this repository

📢 Share it with others

---

<div align="center">

## ❤️ Thank You

**Made with Python, PyTorch & Deep Learning**

</div>
