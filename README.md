
# 📧 Spam Email Detection using Deep Learning (LSTM)

> An intelligent Spam Email Detection system built with TensorFlow, Keras, and LSTM to classify email messages as **Spam** or **Ham** with **98.56% accuracy**.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?style=for-the-badge&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-LSTM-red?style=for-the-badge&logo=keras)
![Accuracy](https://img.shields.io/badge/Accuracy-98.56%25-brightgreen?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

---

## 📌 Project Overview

This project implements a **Deep Learning-based Spam Email Detection System** using an **LSTM (Long Short-Term Memory)** neural network. The model learns patterns from email text and accurately predicts whether an email is **Spam** or **Ham (Not Spam)**.

The model achieved an impressive **98.56% classification accuracy**, making it suitable for intelligent email filtering and NLP learning projects.

---

## ✨ Features

- 📧 Spam & Ham email classification
- 🧠 LSTM-based Deep Learning model
- 🔤 Automatic text preprocessing
- 📊 High prediction accuracy (98.56%)
- ⚡ Real-time email headline prediction
- 💻 Command-line interface for testing
- 🚀 Easy to train with custom datasets

---

## 🛠️ Tech Stack

- Python 3.11
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- NLTK

---

## 📂 Project Structure

```
Spam-Email-Detection/
│
├── spam.csv
├── train_model.py
├── predict.py
├── model.h5
├── tokenizer.pkl
├── requirements.txt
├── README.md
└── assets/
    └── output.png
```

---

## 🧠 Model Architecture

```
Input Text
      │
Text Cleaning
      │
Tokenization
      │
Padding
      │
Embedding Layer
      │
LSTM Layer
      │
Dropout
      │
Dense Layer
      │
Sigmoid Output
      │
Spam / Ham Prediction
```

---

## 📈 Model Performance

| Metric | Value |
|---------|--------|
| Accuracy | **98.56%** |
| Model | LSTM |
| Framework | TensorFlow/Keras |
| Classification | Binary |

---

## ▶️ Sample Prediction

**Input**

```
Free entry in 2 a wkly comp to win FA Cup final tickets.
Text FA to 87121 now!
```

**Output**

```
Prediction: Spam
```

---

## 🚀 Installation

```bash
git clone https://github.com/yourusername/Spam-Email-Detection.git

cd Spam-Email-Detection

pip install -r requirements.txt
```

---

## ▶️ Run the Project

Train the model:

```bash
python train_model.py
```

Predict a new email:

```bash
python predict.py
```

---

## 📊 Future Improvements

- Streamlit Web Application
- Email Attachment Analysis
- Transformer/BERT-based Classification
- REST API Integration
- Real-time Email Filtering
- Explainable AI Predictions

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome. Feel free to fork this repository and submit a pull request.

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ Support

If you found this project useful, please consider giving it a **⭐ Star** on GitHub. It motivates further development and helps others discover the project.

---
**Developed with Saniya Mir ❤️ using Python, TensorFlow, and Deep Learning**