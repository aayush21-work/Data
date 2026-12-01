# Data Science Projects

Two end-to-end projects on financial data, each in a single notebook: from the raw CSV through cleaning, modelling and evaluation to a saved model that can score new data.

## Credit card fraud detection

[credit_card_fraud_detection.ipynb](credit_card_fraud_detection.ipynb)

Can we flag fraudulent card transactions when only 0.17% of them are fraud? With an imbalance like that, a model that never flags anything is 99.8% accurate, so accuracy is useless here. I compared models on PR-AUC and picked the alert threshold by putting a cost on missed fraud and on false alarms.

- Data: 284,807 European card transactions over two days ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud))
- Tools: pandas, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, Optuna, SHAP
- What I did: removed 1,081 duplicate rows that would have leaked between train and test, added log amount and time-of-day features, and compared logistic regression (class weights, undersampling, SMOTE) with Random Forest, XGBoost and LightGBM using stratified cross-validation. Then I tuned XGBoost with Optuna.
- Outcome: test PR-AUC of 0.83, catching 76% of fraud at 95% precision. The cost-based threshold cuts estimated fraud costs by 72% compared with having no model. Resampling did not beat simple class weights, which was a useful lesson in itself.

## Credit score classification

[credit_score_classification.ipynb](credit_score_classification.ipynb)

Can we sort bank customers into Poor, Standard and Good credit score bands from messy monthly records? Most of the work here is the data. Numbers are stored as text, there are junk codes like `_______` and `!@9#%8`, ages of -500, interest rates above 5,000%, and gaps in 70% of the rows.

- Data: 100,000 monthly records for 12,500 customers ([Kaggle](https://www.kaggle.com/datasets/parisrohan/credit-score-classification))
- Tools: pandas, missingno, scikit-learn pipelines, LightGBM, Optuna, SHAP
- What I did: parsed and cleaned every column, turned impossible values into missing ones, and filled the gaps from each customer's own history, from logical rules (the loan count follows from the loan list) and from time patterns (credit history grows by one month per month). Train/test splits keep each customer on one side only.
- Outcome: tuned LightGBM reaches 0.70 macro F1 on customers it has never seen (logistic regression 0.63, majority-class baseline 0.23). A random row split would have reported a score 8.5 points higher, purely from the same customer appearing on both sides.

## Running the notebooks

1. Download the two datasets from the Kaggle links above and put the files in a `data/` folder:
   ```
   data/creditcard.csv
   data/train.csv
   ```
2. Install the packages (tested on Python 3.14):
   ```
   pip install -r requirements.txt
   ```
3. Start Jupyter and run a notebook from top to bottom:
   ```
   jupyter notebook
   ```

Each notebook takes a few minutes, mostly for cross-validation and Optuna tuning. Both save their trained model as a `.joblib` file next to the notebook.

## Packages

| Package | Used for |
|---|---|
| numpy, pandas, scipy | Data handling |
| matplotlib, seaborn | Plots |
| missingno | Visualising missing values |
| scikit-learn | Pipelines, imputation, cross-validation, baseline models, metrics |
| imbalanced-learn | SMOTE and undersampling |
| xgboost, lightgbm | Gradient boosted trees |
| optuna | Hyperparameter tuning |
| shap | Explaining predictions |
| joblib | Saving models |
| notebook | Running the notebooks |
