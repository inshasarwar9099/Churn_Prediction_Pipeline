# Churn_Prediction_Pipeline
Churn_Prediction_Pipeline
1. Imports
We import everything up front. Notice we import the building blocks of a pipeline: Pipeline, ColumnTransformer, scalers, encoders, models, and the tuner.
## 2. Load the Dataset — Telco Customer Churn
We load directly from a public URL so it works in Colab without manual upload.

> **If the URL fails:** download `Telco-Customer-Churn.csv` from Kaggle
> ("Telco Customer Churn"), upload it to Colab using the folder icon on the left,
> then use `df = pd.read_csv("Telco-Customer-Churn.csv")`.
> ## 3. Data Cleaning
Three things to fix before modelling:
1. **`TotalCharges`** is stored as text and has some blank values (for brand-new
   customers). We convert it to a number; blanks become `NaN`.
2. **`customerID`** is just an ID — it carries no predictive signal, so we drop it.
3. **`Churn`** is our **target** (`Yes`/`No`). We map it to `1`/`0` so the model can use it.
4. ## 4. Exploratory Data Analysis (EDA)
Before modelling, always *look* at the data. The most important thing here is the
**class balance** of the target — it decides which metric we trust.
5. Separate Features (X) and Target (y), then split the data
We split before fitting anything, so the test set stays truly unseen. We use stratify=y so the train and test sets keep the same churn ratio.
7. The Pipeline + Comparing Two Models with GridSearchCV
We bundle the preprocessor and a classifier into one Pipeline.

A neat trick: GridSearchCV can compare two different models in a single search by making classifier itself a parameter. It will test Logistic Regression and Random Forest with several settings each, using 5-fold cross-validation, and keep the best.
## 8. Evaluate on the Unseen Test Set
## 10. Final Summary & Insights
- Built a single scikit-learn **Pipeline** combining preprocessing + model, so the same
  object handles raw data start-to-finish (no data leakage, fully reproducible).
- Compared **Logistic Regression** and **Random Forest** in one `GridSearchCV`, tuned
  with 5-fold cross-validation, optimizing **F1** because the data is imbalanced (~27% churn).
- Reported both accuracy and F1 on a held-out test set, and visualized errors with a
  confusion matrix.
- Exported the complete pipeline with **joblib** for reuse/deployment.

**Business takeaway:** customers with short tenure and high monthly charges are the
highest churn risk — the prime targets for retention offers.


