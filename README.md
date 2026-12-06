# Heart Disease Risk Prediction

A machine learning project that predicts the risk of heart disease from patient clinical data. It trains and compares five classification models, picks the best one, and serves predictions through an interactive **Streamlit** web app.

> **Disclaimer:** This is an educational project. It is not a medical device and must not be used for real diagnosis or treatment decisions.

## Features

- **Data cleaning:** duplicate removal, invalid-code flagging (`ca`, `thal`), IQR outlier report, median / most-frequent imputation
- **5 models, before and after tuning:** Logistic Regression, K-Nearest Neighbors, SVM (RBF), Random Forest, Gradient Boosting
- **Hyperparameter tuning:** GridSearchCV and RandomizedSearchCV with 5-fold stratified cross-validation
- **Best model selection** by 5-fold CV ROC-AUC
- **Streamlit app** with four pages:
  - Risk Prediction
  - Data Visualization
  - Model Performance
  - About
- **Google Colab notebook** with the full pipeline and all charts (ROC curves, confusion matrix, feature importance, correlation heatmap, and more)

## Dataset

[UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease): 303 patients, 13 features, binary target (1 = heart disease present).

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Sex (1 = male, 0 = female) |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of the peak exercise ST segment |
| ca | Number of major vessels colored by fluoroscopy |
| thal | Thalassemia test result |

## Results

Test-set metrics after tuning (80/20 stratified split, 61 test samples):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.836 | 0.875 | 0.750 | 0.808 | 0.923 | 0.913 |
| K-Nearest Neighbors | 0.836 | 0.875 | 0.750 | 0.808 | 0.903 | 0.900 |
| **SVM (RBF)** | 0.803 | 0.786 | 0.786 | 0.786 | 0.911 | **0.914** |
| Random Forest | 0.820 | 0.870 | 0.714 | 0.784 | 0.899 | 0.912 |
| Gradient Boosting | 0.820 | 0.840 | 0.750 | 0.792 | 0.903 | 0.907 |

**Best model (highest CV ROC-AUC): SVM (RBF).** With only 61 test samples, differences between models are small and should be read with caution.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the models

```bash
python train.py
```

This cleans the data, tunes all five models, prints the comparison table, and saves the trained models for the app. Takes roughly 2 to 3 minutes on a normal laptop.

### 4. Run the app

```bash
streamlit run app.py
```

## Run in Google Colab

Open `disease_risk_colab.ipynb` in [Google Colab](https://colab.research.google.com) and click **Runtime > Run all**. The notebook downloads the dataset automatically. To use your own CSV, set `USE_UPLOAD = True` in the data cell.

## Project Structure

```
├── app.py                      # Streamlit web app
├── train.py                    # Data cleaning, training, tuning, model saving
├── disease_risk_colab.ipynb    # Colab notebook with the full pipeline and charts
├── requirements.txt            # Python dependencies
└── README.md
```

## Troubleshooting

**`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`**
The saved models were trained with a different scikit-learn version than the one installed. Re-run `python train.py` in your current environment, or install the same scikit-learn version used for training. Pickled scikit-learn models are not guaranteed to load across versions, so pin the version in `requirements.txt`. This also applies to models downloaded from the Colab notebook.

## Tech Stack

Python, scikit-learn, pandas, NumPy, Matplotlib, Streamlit, joblib
