# Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to churn based on customer demographics, services subscribed, contract type, tenure, and billing information.

The application includes the complete machine learning workflow from data preprocessing to model prediction through a simple Flask web application.

---

## Features

- End-to-End Machine Learning Pipeline
- Data Ingestion
- Data Transformation
- Feature Engineering
- Multiple Model Training
- Best Model Selection
- Customer Churn Prediction
- Churn Probability Prediction
- Flask Web Application
- Responsive User Interface

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- LightGBM
- Flask
- HTML
- Bootstrap

---

## Project Workflow

```text
Dataset
   ↓
Data Ingestion
   ↓
Data Transformation
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Saving
   ↓
Prediction Pipeline
   ↓
Flask Web Application
```

---

## Machine Learning Models

The following algorithms were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost
- XGBoost
- CatBoost

**Best Model:** Logistic Regression

**Accuracy:** 82.11%

---

## Dataset

This project uses the **Telco Customer Churn Dataset**.

**Target Variable:** `Churn`

The dataset contains customer demographic information, subscribed services, billing details, and customer churn status.

---

## Running the Project

### Clone the repository

```bash
git clone https://github.com/digvijay-data/customer-churn-prediction.git
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## Project Structure

```text
Customer-Churn-Prediction/
│
├── artifacts/
├── notebook/
├── src/
│   ├── components/
│   ├── pipeline/
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
│
├── templates/
│   └── home.html
│
├── static/
├── app.py
├── requirements.txt
├── setup.py
└── README.md
```

---

## Future Improvements

- Hyperparameter Tuning
- Docker Support
- Cloud Deployment
- LLM-powered Customer Retention Assistant

---

## Author

**Digvijay Singh Chauhan**

AI & Machine Learning Enthusiast