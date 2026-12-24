CyberShield Analytics — Machine Learning based Cyber Security Analytics for Social media platforms

A full-stack **Flask + MySQL + Machine Learning** web application for detecting fake and suspicious accounts across **Instagram, Twitter/X, and Facebook**. It combines **supervised classification**, **unsupervised anomaly detection & clustering**, **Explainable AI (per-account feature contributions)**, and **PDF security reporting** behind a secure, role-based web interface.


## Key Features

- **Hybrid ML Pipeline:** Combines supervised classification (`Random Forest`, selected for highest ROC-AUC and calibrated probabilities) with unsupervised `Isolation Forest` anomaly detection and `K-Means` clustering.
- **Explainable AI (XAI):** Interactive `Chart.js` horizontal bar chart showing the top contributing features behind each individual account prediction.
- **Downloadable PDF Security Reports:** Generate timestamped forensic reports for any scanned account using `ReportLab`, plus full CSV export of scan history.

## Project Architecture

```text
├── app.py                   # Flask routes, hybrid risk engine, XAI & PDF generation
├── config.py                # Environment-based configuration
├── models.py                # SQLAlchemy ORM models (User, Prediction, ModelLog)
├── requirements.txt         # Python dependencies
├── data/
│   ├── raw/                 # Multi-platform dataset (fake_social_media_global_2.0_with_missing.xlsx)
│   └── processed/           # Preprocessed train/test splits (splits.pkl)
├── ml/
│   ├── preprocess.py        # Feature engineering & leak-free train/test preprocessing
│   ├── unsupervised.py      # K-Means clustering, Isolation Forest & 2D PCA plots
│   └── train_models.py      # Trains & evaluates 5 supervised models; saves best model
├── saved_models/            # Serialized models (.pkl) and metrics.json
├── static/
│   ├── css/style.css        # Dark cybersecurity UI styling
│   ├── js/main.js           # Client-side UI interactions
│   └── plots/               # High-res evaluation & PCA plots (300 DPI)
└── templates/               # Bootstrap 5 Jinja2 HTML templates
```

---

## Dataset Source

This project uses a multi-platform synthetic dataset covering **Instagram**, **Twitter/X**, and **Facebook** profiles with realistic missing values (~10–12%). To prevent data leakage, `ml/preprocess.py` performs the train/test split (`80% / 20%`, resulting in 2,400 training and 600 unseen test accounts) **before** fitting the imputer, scaler, and encoder strictly on the training set.

---

## Model Evaluation Results (Unseen Test Set)

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7333 | 0.6040 | 0.7123 | 0.6537 | 0.8156 |
| Decision Tree | **0.9267** | 0.8717 | **0.9292** | **0.8995** | 0.9508 |
| SVM (RBF) | 0.8583 | 0.7571 | 0.8821 | 0.8148 | 0.9249 |
| **Random Forest (Deployed)** | 0.9117 | **0.9595** | 0.7830 | 0.8623 | **0.9848** |
| XGBoost | 0.9200 | 0.9059 | 0.8632 | 0.8841 | 0.9842 |

> **Why Random Forest was chosen for deployment:** Although Decision Tree achieved the highest standalone accuracy (92.67%) and F1-score (0.8995), single trees tend to output extreme probabilities (`0%` or `100%`). Random Forest achieved the highest **ROC-AUC (0.9848)** and **Precision (95.95%)**, producing smoother, better-calibrated risk probabilities and fewer false alarms in the live web app.

License
Academic / Research Project — CyberShield Analytics (2026).
