# Customer Churn Prediction

This project predicts whether a telecom customer is likely to leave the company (churn) based on customer information such as tenure, contract type, internet service, monthly charges and other service-related features.

The project was built as an end-to-end machine learning application using Python and Flask. It includes the complete ML workflow, from data preprocessing to model deployment through a simple web interface.

---

## Features

- End-to-End Machine Learning Pipeline
- Data Preprocessing
- Feature Transformation
- Multiple Model Training
- Automatic Best Model Selection
- Customer Churn Prediction
- Churn Probability Score
- Flask Web Application

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- Flask
- HTML
- Bootstrap

---

## Project Workflow

```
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

After evaluation, **Logistic Regression** achieved the best performance with an accuracy of approximately **82.11%**.

---

## Running the Project

Clone the repository

```bash
git clone https://github.com/digvijay-data/customer-churn-prediction.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Dataset

This project uses the **Telco Customer Churn** dataset.

**Target Variable:** `Churn`

The dataset contains customer demographic information, subscribed services, billing details, and customer churn status.

```

## Project Structure

```
Customer-Churn-Prediction/

│── artifacts/
│── notebook/
│── src/
│── templates/
│── static/
│── app.py
│── requirements.txt
│── setup.py
│── README.md
```

---

## Future Improvements

- Hyperparameter Tuning
- Model Deployment on Cloud
- Customer Retention Recommendation System
- LLM Integration

---

## Author

**Digvijay Singh Chauhan**

AI & Machine Learning Enthusiast

