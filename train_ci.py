
# ===== 1. Import the libraries =====
import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# ===== 2. Read and prepare the data =====
df = pd.read_csv("churn_data.csv")
df = df.rename(columns={
    "salaire": "salary",
    "abonnement": "subscription",
    "anciennete": "tenure",
    "consommation": "usage"
})
df["subscription"] = df["subscription"].replace({"Basique": "Basic"})
# get_dummies: turn the text “subscription” into 0/1 columns
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["subscription"]
)
y = df["churn"]


# ===== 3. Train the model =====
# random_state=42: same result at each run (essential in CI)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X, y)


# ===== 4. Write the model into the “model” folder =====
# save_model refuses to write into a non-empty folder: we delete the old one first
# (essential to rerun the script, or for a second Jenkins build)
shutil.rmtree("model", ignore_errors=True)

# No MLflow server here: we write directly into an ordinary folder,
# exactly like export_model.py in Lab 5.
mlflow.sklearn.save_model(
    model,
    "model",
    serialization_format="cloudpickle"
)

print("Model trained and written to the model/ folder")
