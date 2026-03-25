# 🔐 Phishing Website Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Machine Learning](https://img.shields.io/badge/ML-Classification-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Overview
This project detects phishing websites using machine learning. It trains a classifier on structured website features and predicts whether a website is **legitimate** or **phishing**.

The code is designed to work with common phishing datasets where the target column may be named `class`, `Class`, `label`, `Label`, `result`, `Result`, or `status`.

## 🚀 Features
- Data preprocessing and cleaning
- Automatic label-column detection
- Train/test split with stratification
- Random Forest baseline model
- Classification report, confusion matrix, and ROC curve
- Saved trained model for reuse
- Single-row prediction script for new website feature inputs

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## 📂 Project Structure
```bash
phishing-website-detection-ml/
│── data/
│   └── phishing.csv
│── models/
│   └── phishing_model.joblib
│── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── metrics.txt
│── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
│── requirements.txt
│── .gitignore
│── LICENSE
│── README.md
```

## 📊 Dataset
Place your dataset inside the `data/` folder and name it `phishing.csv`.

Recommended label values:
- `1` → phishing
- `0` → legitimate

If your dataset uses values like `-1` and `1`, the project converts them automatically.

## ⚙️ Installation
```bash
git clone https://github.com/your-username/phishing-website-detection-ml.git
cd phishing-website-detection-ml
pip install -r requirements.txt
```

## ▶️ Usage
### 1) Train the model
```bash
python src/train_model.py
```

### 2) Predict on a new sample
```bash
python src/predict.py
```

## 📉 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## 🤖 Model
The starter version uses **Random Forest** because it performs well on tabular classification tasks and is easy to tune.

## 🔮 Future Improvements
- Compare Logistic Regression, SVM, XGBoost, and Random Forest
- Use SMOTE for class balancing
- Build a Streamlit web interface
- Add browser-extension style URL checking

## 📜 License
This project is licensed under the MIT License.
