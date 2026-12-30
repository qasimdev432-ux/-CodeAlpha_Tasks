# Disease Prediction from Medical Data

**CodeAlpha Machine Learning Internship, Task 4**

A machine learning project that predicts whether a breast tumour is **malignant** or **benign** from measurements of cell nuclei.

## Dataset
Breast Cancer Wisconsin (Diagnostic), from the UCI Machine Learning Repository, loaded through `scikit-learn`.

- 569 records: 357 benign, 212 malignant
- 30 numerical features (radius, texture, perimeter, area, concavity and others)
- No missing values

## Workflow
1. Load and explore the data
2. Split into training (80%) and test (20%) sets, stratified by class
3. Scale features for Logistic Regression and SVM
4. Compare models with 5-fold cross-validation on the training data
5. Evaluate on the test set
6. Review feature importance and save the selected model

## Results

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.996** | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| SVM | 0.995 | 0.974 | 1.000 | 0.929 | 0.963 | 0.995 |
| Random Forest | 0.988 | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |

Precision, recall and F1 refer to the malignant class.

**Selected model:** Logistic Regression, because it had the highest cross-validation ROC-AUC. SVM and Random Forest scored slightly higher on test accuracy, but the test set was not used to choose the model.

## Project Files

| File | Description |
|---|---|
| `CodeAlpha_Disease_Prediction.ipynb` | Full code, outputs and charts |
| `disease_prediction_model.pkl` | Saved model |
| `requirements.txt` | Python libraries needed |

## How to Run

**Google Colab:** upload the notebook and select **Runtime → Run all**.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook CodeAlpha_Disease_Prediction.ipynb
```

## Tools
Python, pandas, scikit-learn, Matplotlib, joblib

## Limitations
- The dataset is small, with only 114 test records.
- Some malignant cases are still missed.
- This is a learning project and must not be used for medical diagnosis.