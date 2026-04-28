# 📊 Customer Churn Predictor

A machine learning web app that predicts whether a telecom customer will churn using **XGBoost** classification.

## 🚀 Live Demo
> Deploy to [Streamlit Cloud](https://streamlit.io/cloud) for free.

## 📊 Model Performance
| Metric | Score |
|--------|-------|
| AUC-ROC | 0.726 |
| Accuracy | 72% |
| F1 (Churn) | 0.39 |

## 🧠 Features Used
- Tenure, Monthly & Total Charges
- Contract type (Month-to-month / Annual / Biennial)
- Internet service type
- Tech support & Online security
- Senior citizen, Dependents, Paperless billing
- Number of services subscribed

## 🛠️ Tech Stack
- **Model**: XGBoost Classifier
- **Frontend**: Streamlit
- **Data**: Synthetic telecom dataset (6,000 records)
- **Visualization**: Matplotlib

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-classifier
cd customer-churn-classifier
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## 📁 Project Structure
```
customer-churn-classifier/
├── app.py
├── train_model.py
├── model.pkl
├── scaler.pkl
├── model_stats.json
├── churn_data.csv
├── requirements.txt
└── README.md
```

---
*Built as part of an ML portfolio project.*
