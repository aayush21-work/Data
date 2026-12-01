# Data Science Projects

Two end-to-end projects on financial data, each in a single notebook: from the raw CSV through cleaning, modelling and evaluation to a saved model that can score new data.

## Fraud triage under a review budget

[credit_card_fraud_detection.ipynb](credit_card_fraud_detection.ipynb)

A fraud team can only review so many alerts a day. Which transactions should they look at first? Underneath that is a hard modelling problem: only 0.17% of transactions are fraud, so a model that never flags anything is 99.8% accurate. I compared models on PR-AUC, picked the alert threshold by putting a cost on missed fraud and on false alarms, and then ranked alerts for a team with fixed capacity.

- Data: 284,807 European card transactions over two days ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud))
- Tools: pandas, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, Optuna, SHAP
- What I did: removed 1,081 duplicate rows that would have leaked between train and test, added log amount and time-of-day features, and compared logistic regression (class weights, undersampling, SMOTE) with Random Forest, XGBoost and LightGBM using stratified cross-validation. Then I tuned XGBoost with Optuna.
- Outcome: test PR-AUC of 0.83, catching 76% of fraud at 95% precision. The cost-based threshold cuts estimated fraud costs by 72% compared with having no model. Resampling did not beat simple class weights, which was a useful lesson in itself.
- Triage: with time for only 25 reviews, ranking by expected loss (probability corrected for the class weight, times amount) recovers 67% of the fraud money in the test set, against 16% when ranking by probability. Once the team can review about 100 alerts the two rankings recover similar amounts, and the probability ranking catches more cases.

## Credit downgrade early warning

[credit_score_classification.ipynb](credit_score_classification.ipynb)

Which bank customers are about to drop a credit band next month? Before that question can be asked, the data has to be usable, and most of the work here is the data. Numbers are stored as text, there are junk codes like `_______` and `!@9#%8`, ages of -500, interest rates above 5,000%, and gaps in 70% of the rows.

- Data: 100,000 monthly records for 12,500 customers ([Kaggle](https://www.kaggle.com/datasets/parisrohan/credit-score-classification))
- Tools: pandas, missingno, scikit-learn pipelines, LightGBM, Optuna, SHAP
- What I did: parsed and cleaned every column, turned impossible values into missing ones, and filled the gaps from each customer's own history, from logical rules (the loan count follows from the loan list) and from time patterns (credit history grows by one month per month). Train/test splits keep each customer on one side only.
- Outcome: tuned LightGBM reaches 0.70 macro F1 on customers it has never seen (logistic regression 0.63, majority-class baseline 0.23). A random row split would have reported a score 8.5 points higher, purely from the same customer appearing on both sides.
- Early warning: using months 1 to 7 to predict month 8 (with imputation redone so month 8 never leaks in), the band itself is no better than "same as last month", which is right 86% of the time. But a downgrade model ranks customers at 4.5 times the random rate (PR-AUC 0.29 against 0.06), and flagging 10% of customers catches 42% of next month's downgrades.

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
