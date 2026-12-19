# Datheon Customer Churn Intelligence
End-to-end Data Analytics + Statistics + ML + Power BI + Streamlit scaffold.

**Dataset truth:** IBM Telco Customer Churn is a fictional/sample educational dataset, not live customer data. No synthetic rows are generated. See `01_Dataset/DATASET_SOURCE.md`.

## Windows setup
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name datheon-churn --display-name "Python (Datheon Churn)"
python 05_Python_Source/data_loader.py --download
python main.py
jupyter lab
```
Run analytics notebooks, then ML notebooks. Train: `python 05_Python_Source/model_training.py`.
Apps:
`streamlit run 06_Streamlit_Applications/Analytics_Dashboard/dashboard.py`
`streamlit run 06_Streamlit_Applications/ML_Prediction_App/app.py`
Power BI `.pbix` must be created in Power BI Desktop; theme, DAX and build guide are supplied.
