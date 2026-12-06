import pandas as pd

from src.predict import predict_churn


DATA_PATH = "data/Churn_Modelling.csv"

df = pd.read_csv(DATA_PATH)

# Select one customer
customer = df.iloc[0].to_dict()

# Remove the target and identifier columns
for column in [
    "Exited",
    "RowNumber",
    "CustomerId",
    "Surname"
]:
    customer.pop(column, None)

result = predict_churn(customer)

print("Prediction successful")
print("--------------------")
print("Input customer:")
print(customer)
print()
print("Prediction result:")
print(result)