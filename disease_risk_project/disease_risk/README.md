# 🫀 Heart Disease Risk Prediction System
End-to-end ML application (Devixo Solutions – AI/ML Internship, Task 04): data processing → 5 models → tuning → saved model → Streamlit app → deployment.

**Live Demo:** https://disease-risk-7scxbhvjansfd4piu2u3xm.streamlit.app/

## Project structure
```
app.py              Streamlit application (4 pages)
train.py            Full training pipeline (run once to (re)create models/ and reports/)
preprocessing.py    Cleaning, outlier capping, feature engineering, sklearn preprocessing pipeline
data/heart.csv      UCI Cleveland Heart Disease dataset (303 rows, 13 features)
models/             best_model.joblib, all_models.joblib, metadata.json
reports/            model_comparison.csv, ROC / confusion / importance / tuning plots, outlier report
requirements.txt    pinned dependencies
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py            # optional – models are already included
streamlit run app.py
```

## What was done (mapped to the task requirements)
| Requirement | Implementation |
|---|---|
| Real-world dataset | UCI Cleveland Heart Disease (patients, clinical measurements) |
| Missing values | Invalid codes (`ca=4`, `thal=0`) → NaN; median / most-frequent imputation inside the pipeline |
| Duplicates | 1 duplicate row removed (303 → 302) |
| Outliers | IQR detection report + IQR winsorising (`IQRClipper`, fitted on train only → no leakage) |
| Encoding / scaling | One-hot encoding for categoricals, StandardScaler for numerics |
| Feature engineering | heart-rate reserve %, high-BP flag, high-cholesterol flag, age × ST-depression |
| ≥ 4 models | Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting |
| Metrics | Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC |
| Tuning | `GridSearchCV` (LogReg, KNN) and `RandomizedSearchCV` (SVM, RF, GB); before-vs-after table + chart |
| Model saving | `joblib` – the whole pipeline (preprocessing + model) is saved, so raw user input can be fed directly |
| Streamlit app | Input form → **Predict** button → prediction, probability gauge, risk indicators, feature importance |
| Bonus | Probability ✔ Feature importance ✔ Data-visualisation page ✔ Model-performance page ✔ Multiple-model selection ✔ |

## Methodology notes
* **Label fix:** in this copy of the dataset `target = 1` actually marks *healthy* patients (they have higher max heart rate and lower ST depression). It is recoded so `1 = disease`.
* **Fair model selection:** best model = highest 5-fold CV ROC-AUC on the training set; the 20 % hold-out test set is used only for reporting.
* **Caveat:** ~300 patients ⇒ test metrics are noisy (one patient ≈ 1.6 % accuracy); differences between the top models are within noise. Educational use only, not medical advice.

## Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repo and push this folder:
   ```bash
   git remote add origin https://github.com/<your-username>/disease-risk-prediction.git
   git branch -M main && git push -u origin main
   ```
2. Go to https://share.streamlit.io → **New app** → choose the repo, branch `main`, main file `app.py` → **Deploy**.
3. Paste the public URL here: `https://<your-app>.streamlit.app`

> Keep `requirements.txt` pinned: scikit-learn pickles are version-sensitive. If the cloud build uses a different Python, run `python train.py` there or re-train and commit the new `models/`.
