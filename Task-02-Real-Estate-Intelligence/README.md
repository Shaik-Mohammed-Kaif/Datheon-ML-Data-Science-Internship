# Task 02 — Real Estate Intelligence & Housing Price Prediction

An end-to-end portfolio project combining business understanding, data quality, advanced Pandas, EDA, descriptive/inferential statistics, OLS/Ridge/Lasso regression, Plotly and Streamlit.

## Important scope note
The selected California Housing data is historical, district-level and based on 1990 census observations. It is not live property data, not individual-home data and not a current valuation source. The target is capped at $500,001.

## Quick start (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/download_data.py
```

## Notebook execution order
1. `01_Business_Understanding.ipynb`
2. `02_Data_Loading_and_Inspection.ipynb`
3. `03_Data_Cleaning_and_Validation.ipynb`
4. `04_Exploratory_Data_Analysis.ipynb`
5. `05_Advanced_Pandas_Business_Analysis.ipynb`
6. `06_Statistical_Analysis.ipynb`
7. `07_Feature_Engineering.ipynb`
8. `08_Regression_Model_Training.ipynb`
9. `09_Model_Evaluation_and_Interpretation.ipynb`

Open `notebooks/` in VS Code or Jupyter and run each notebook from top to bottom. The dataset download requires an internet connection.

## Dashboard
After notebook 03:
```powershell
streamlit run dashboard/app.py
```
Run notebooks 08 and 09 before using the Prediction Studio page.

## Dataset
CSV: https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv  
Dataset notes: https://github.com/ageron/handson-ml2/blob/master/datasets/housing/README.md

The dataset notes describe 20,640 observations, 10 columns and 207 missing `total_bedrooms` values in this version. Confirm these counts against the downloaded file before analysis.

## Project structure
- `data/raw/`: unchanged source CSV
- `data/processed/`: cleaned and engineered data
- `notebooks/`: phase-based analysis
- `src/`: reusable loading, preprocessing and metric helpers
- `dashboard/`: Streamlit multi-page app
- `outputs/`: figures, tables and metrics
- `models/`: serialized model pipelines
- `reports/`: business and model reports

## Quality and modelling principles
- Never overwrite raw data.
- Record cleaning choices and before/after validation.
- Fit preprocessing only within training folds.
- Tune alpha using cross-validation on training data.
- Evaluate final models on the held-out test set.
- Treat inferential results as exploratory due to geographic clustering and observational sampling.
- Do not interpret correlation as causation.

## Current state
This package provides project setup, BRD, notebook code and dashboard source. Run the notebooks locally to generate the raw/processed CSV, figures, model artifacts and actual metric values. No performance scores are pre-filled.
