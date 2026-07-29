#from src.logger import logging

#logging.info("Application Started")
#from src.logger import logging
#from src.exception import CustomException
#import sys

#try:
 #   logging.info("Application Started")
  #  a = 10
   # b = 0
    #c = a / b

#except Exception as e:
 #   logging.info("An error occurred")
  #  raise CustomException(e, sys)
#from src.components.data_ingestion import DataIngestion

#if __name__ == "__main__":
 #   obj = DataIngestion()

  #  train_path, test_path = obj.initiate_data_ingestion()

  #  print(train_path)
   # print(test_path)

#from src.components.data_ingestion import DataIngestion
#from src.components.data_transformation import DataTransformation

#if __name__ == "__main__":

 #   ingestion = DataIngestion()

  #  train_path, test_path = ingestion.initiate_data_ingestion()

 #   transformation = DataTransformation()

  #  train_arr, test_arr, preprocessor_path = transformation.initiate_data_transformation(
  #      train_path,
  #      test_path
 #   )

  #  print(train_arr.shape)
   # print(test_arr.shape)
  #  print(preprocessor_path)

#from src.components.data_ingestion import DataIngestion
#from src.components.data_transformation import DataTransformation
#from src.components.model_trainer import ModelTrainer

#if __name__ == "__main__":

  #  ingestion = DataIngestion()

 #   train_path, test_path = ingestion.initiate_data_ingestion()

  #  transformation = DataTransformation()

#    train_arr, test_arr, _ = transformation.initiate_data_transformation(
 #       train_path,
  #      test_path
 #   )

  #  trainer = ModelTrainer()

 #   accuracy = trainer.initiate_model_trainer(
  #      train_arr,
 #       test_arr
 #   )

#    print("\nFinal Accuracy:", accuracy)
#from src.pipeline.predict_pipeline import PredictPipeline, CustomData

#if __name__ == "__main__":

 #   data = CustomData(
  #      gender="Female",
   #     SeniorCitizen=0,
    #    Partner="Yes",
     #   Dependents="No",
      #  tenure=12,
       # PhoneService="Yes",
        #MultipleLines="No",
  #      InternetService="Fiber optic",
 #       OnlineSecurity="No",

#        OnlineBackup="Yes",
 
 #       DeviceProtection="No",
 #       TechSupport="No",
 #       StreamingTV="Yes",
 #       StreamingMovies="Yes",
 #       Contract="Month-to-month",
 #       PaperlessBilling="Yes",
  #      PaymentMethod="Electronic check",
 #       MonthlyCharges=85.5,
 #       TotalCharges=1026.0
#    )

 #   pred_df = data.get_data_as_dataframe()

  #  pipeline = PredictPipeline()

 #   prediction, probability = pipeline.predict(pred_df)

  #  risk = probability[0][1] * 100

 #   print("Prediction:", prediction[0])
 #   print(f"Churn Probability: {risk:.2f}%")

from flask import Flask, render_template, request

from src.pipeline.predict_pipeline import PredictPipeline, CustomData

application = Flask(__name__)
app = application


@app.route("/")
def index():
    return render_template("home.html")


@app.route("/predict", methods=["GET","POST"])
def predict():
    if request.method == "GET":
        return render_template("home.html")
    data = CustomData(

        gender=request.form.get("gender"),
        SeniorCitizen=int(request.form.get("SeniorCitizen")),
        Partner=request.form.get("Partner"),
        Dependents=request.form.get("Dependents"),
        tenure=float(request.form.get("tenure")),
        PhoneService=request.form.get("PhoneService"),
        MultipleLines=request.form.get("MultipleLines"),
        InternetService=request.form.get("InternetService"),
        OnlineSecurity=request.form.get("OnlineSecurity"),
        OnlineBackup=request.form.get("OnlineBackup"),
        DeviceProtection=request.form.get("DeviceProtection"),
        TechSupport=request.form.get("TechSupport"),
        StreamingTV=request.form.get("StreamingTV"),
        StreamingMovies=request.form.get("StreamingMovies"),
        Contract=request.form.get("Contract"),
        PaperlessBilling=request.form.get("PaperlessBilling"),
        PaymentMethod=request.form.get("PaymentMethod"),
        MonthlyCharges=float(request.form.get("MonthlyCharges")),
        TotalCharges=float(request.form.get("TotalCharges"))
    )

    pred_df = data.get_data_as_dataframe()

    pipeline = PredictPipeline()

    prediction, probability = pipeline.predict(pred_df)

    risk = probability[0][1] * 100

    if prediction[0] == 1:
        result = "Customer is likely to Churn"
    else:
        result = "Customer is likely to Stay"

    return render_template(
        "home.html",
        prediction=result,
        probability=round(risk, 2)
    )

if __name__ == "__main__":
    app.run(debug=False)