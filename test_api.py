
import requests

URL = "http://localhost:8000"

# 1. Check if the API is alive
print("GET /health ->", requests.get(URL + "/health").json())

# 2. A customer with low usage and low seniority
customer = {
    "age": 35,
    "salary": 2500,
    "subscription": "Standard",
    "tenure": 1,
    "usage": 10
}

r = requests.post(URL + "/predict", json=customer)
print("POST /predict (customer 1) ->", r.status_code, r.json())

# 3. A loyal customer: high usage, high seniority
customer2 = {
    "age": 50,
    "salary": 4000,
    "subscription": "Premium",
    "tenure": 10,
    "usage": 80
}

r = requests.post(URL + "/predict", json=customer2)
print("POST /predict (customer 2) ->", r.status_code, r.json())

# 4. A deliberate error: the age is text
bad = dict(customer, age="abc")

r = requests.post(URL + "/predict", json=bad)
print("POST /predict (age='abc') ->", r.status_code)
print("Message :", r.json()["detail"][0]["msg"])
