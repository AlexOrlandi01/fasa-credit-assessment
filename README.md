# fasa-credit-assessment
Fasanara Credit Risk Prediction Challenge

## Set up
1. Forked this repository to GitHub account.
2. Cloned forked repository to my local machine.
3. Created a new branch for your work.
4. Installed any necessary dependencies.

### Dependencies
- Python 3.12
- Set up

```bash
pip install uv
uv sync
```

### Architecture

## data

- flag_df.csv 
- full_df.csv
- mixed_df.csv
- scoring_companies.csv
- test_df.csv
- train_companies.csv
- train_df.csv
- train_narratives.csv
- train_outcomes.csv

## frontend

- app.py (using streamlit)
- my_logo.jpg (Fasanara logo)

## notebooks

- eda.ipynb (exploratory data analysis)
- eval.ipynb (evaluation on test_data)
- ml.ipynb (creation of a baseline machine learning model)

## outputs

- best_model.pkl (I saved the model to use it on test_data)
- model_columns.pkl (I saved the columns order)
- predictions.csv (predictions output, with readable explanation)
- scaler.pkl (I saved the scaler function)

### Business problem

Small and medium enterprises and company borrowers need a credit risk screening support tool.

### Solution (what I built)

- Interactive dashboard deployed as streamlit UI for good and easy user-experience
- Explanations are translated into human-readable business insights
- Baseline model based on numerical, categorical, and text variables
- Feature engineering and EDA: extensive data engineering pipeline