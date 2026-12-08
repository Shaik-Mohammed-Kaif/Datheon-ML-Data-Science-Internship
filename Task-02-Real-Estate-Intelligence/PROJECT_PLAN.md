# Project plan and execution order

1. Read `BUSINESS_REQUIREMENTS.md` and `README.md`.
2. Create environment and install `requirements.txt`.
3. Run `python src/download_data.py` to download the CSV into `data/raw/`.
4. Execute notebooks in numerical order:
   - 01 Business Understanding
   - 02 Data Loading & Inspection
   - 03 Data Cleaning & Validation
   - 04 Exploratory Data Analysis
   - 05 Advanced Pandas & Business Analysis
   - 06 Descriptive & Inferential Statistics
   - 07 Feature Engineering & Modelling Dataset
   - 08 OLS, Ridge & Lasso Training
   - 09 Model Evaluation & Interpretation
5. Run `streamlit run dashboard/app.py`.
6. Review `reports/` and `outputs/`, then update the final results in README.

Do not run later notebooks before their prerequisite files exist. The notebooks are templates with executable analysis cells; outputs are generated on the user's machine when run.
