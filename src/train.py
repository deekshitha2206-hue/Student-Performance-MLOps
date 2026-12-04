
import os
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load dataset
df = pd.read_csv("data/student_data.csv")

X = df.drop("final_score", axis=1)
y = df["final_score"]


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 3. Create and train model
model = LinearRegression()
model.fit(X_train, y_train)


# 4. Make predictions
predictions = model.predict(X_test)


# 5. Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Training Completed!")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)


# 6. MLflow experiment tracking
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("student-performance-prediction")

with mlflow.start_run():
    mlflow.log_param("model", "LinearRegression")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("MSE", mse)
    mlflow.log_metric("R2_Score", r2)

    mlflow.sklearn.log_model(model, name="student-performance-model")


# 7. Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/student_model.pkl")

print("\nModel saved successfully!")
print("Model path: models/student_model.pkl")
print("MLflow experiment tracking completed!")
