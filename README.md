# SuperKart Sales Forecasting: MLOps Pipeline

Automated pipeline that validates the SuperKart sales data, prepares it, tunes an XGBoost
forecasting model with MLflow tracking, commits the best model back to `main`, and serves it
through a Streamlit app on Streamlit Community Cloud.

## Structure
```
superkart_mlops/
├── .github/workflows/pipeline.yml   # CI/CD: register -> prep -> train -> commit model
├── data/SuperKart.csv               # raw dataset
├── src/
│   ├── data_register.py             # schema validation + registration
│   ├── data_prep.py                 # cleaning, column removal, train/test split
│   └── train.py                     # GridSearchCV tuning + MLflow tracking
├── model/                           # best model, committed by the pipeline
├── deployment/
│   ├── app.py                       # Streamlit app
│   └── requirements.txt             # app dependencies
└── requirements.txt                 # pipeline dependencies
```

## Run locally
```bash
pip install -r requirements.txt
python src/data_register.py
python src/data_prep.py
python src/train.py
pip install -r deployment/requirements.txt
streamlit run deployment/app.py
```
