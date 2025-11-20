# Credit Card Fraud Detection

This project builds a machine learning model to detect fraudulent credit card transactions.

## Project Structure

- `data/creditcard.csv` – synthetic credit card transaction dataset
- `src/train_model.py` – script to train Logistic Regression model
- `model/` – saved model (`fraud_model.pkl`) and scaler (`scaler.pkl`)
- `app/flask_app.py` – Flask web application
- `app/templates/index.html` – HTML template for Flask app
- `app/streamlit_app.py` – Streamlit web application
- `notebooks/EDA.ipynb` – basic exploratory data analysis
- `requirements.txt` – project dependencies

## How to Run

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. To retrain the model:

```bash
python src/train_model.py
```

4. To run the Flask app:

```bash
cd app
python flask_app.py
```

Then open `http://127.0.0.1:5000` in your browser.

5. To run the Streamlit app:

```bash
cd app
streamlit run streamlit_app.py
```

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Flask
- Streamlit
