# Bank Customer Churn Prediction — ANN

This project follows the supplied ANN Mini-Project Manual (Steps 0–9).

## Important dataset requirement
Place the official `Churn_Modelling.csv` file in this folder. It was not present among the uploaded files in this chat; the uploaded notebook was a different telecom-churn project, so it is not used here.

Expected dataset: 10,000 rows, 14 columns, target column `Exited` (1 = left, 0 = stayed).

## Files
- `train.ipynb` — detailed step-by-step learning notebook with a 2–3 line "My understanding" prompt after every step.
- `app.py` — Streamlit prediction interface.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and deployment guide.

After training, the notebook creates:
- `model.keras`
- `preprocessor.pkl`

## Run locally
1. Install Python 3.10 or 3.11.
2. Put `Churn_Modelling.csv` beside this README.
3. Create and activate a virtual environment.
4. Install dependencies: `pip install -r requirements.txt`
5. Open and run `train.ipynb` from top to bottom.
6. Confirm `model.keras` and `preprocessor.pkl` were created.
7. Start the app: `python -m streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, `model.keras`, and `preprocessor.pkl`.
2. The CSV and notebook are not required by the deployed app after the model artifacts have been trained.
3. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
4. Deploy. The app will load the model and preprocessor from the repository root.

Do not commit private customer data to a public repository. The provided dataset is typically a public educational dataset, but check its license and your course requirements before publishing it.

## Model details
- Inputs: 8 numeric + Geography + Gender
- Preprocessing: StandardScaler + OneHotEncoder
- ANN: 13 → Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid)
- Training: up to 50 epochs, batch size 32, validation split 0.20, EarlyStopping(patience=5)
- Evaluation: accuracy, confusion matrix, classification report, class-1 recall
- Default decision threshold: 0.50

## Notes
The exact test metrics and predictions are generated only when you run the notebook with the correct CSV. They are deliberately not fabricated here. The Streamlit app includes a threshold slider as an optional extension; its default remains the manual's 0.50.
