from pydantic import ValidationError

from app.schemas import CustomerFeatures


valid_customer = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88
}


customer = CustomerFeatures.model_validate(valid_customer)

print("Valid customer accepted")
print(customer)
print()
print("Converted model input:")
print(customer.model_dump(by_alias=True))


invalid_customer = {
    "CreditScore": 1200,
    "Geography": "India",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88
}

try:
    CustomerFeatures.model_validate(invalid_customer)
except ValidationError as error:
    print()
    print("Invalid customer correctly rejected")
    print(error)

customer_with_extra_field = {
    **valid_customer,
    "RandomColumn": "unexpected"
}

try:
    CustomerFeatures.model_validate(customer_with_extra_field)
except ValidationError as error:
    print()
    print("Extra field correctly rejected")
    print(error)