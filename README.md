## 📂 `sms_spam/README.md`
```markdown
# SMS Spam Classifier

This project classifies SMS messages as **Spam** or **Ham (Legitimate)**.

## Dataset
- Source: [Kaggle – SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- Place the dataset CSV (e.g., `spam.csv`) inside this folder.

## Model
- Text preprocessing: **TF-IDF Vectorization**
- Classifier: **Multinomial Naive Bayes**

## How to Run
```bash
cd sms_spam
python sms_spam_detector.py
