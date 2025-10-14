
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle


# 1. Load dataset
print("Loading dataset...")
diabetes_dataset = pd.read_csv("diabetes.csv")

# 2. Split features and target
X = diabetes_dataset.drop(columns="Outcome", axis=1)
#X.drop(columns=["Pregnancies","SkinThickness","Insulin"],inplace=True)# for streamlit
X.drop(columns=["Pregnancies","SkinThickness"],inplace=True)# for fastapi

Y = diabetes_dataset["Outcome"]

# 3. Standardize the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# 5. Train model
classifier = svm.SVC(kernel="linear")
classifier.fit(X_train, Y_train)
# 6. Evaluate model
X_train_prediction = classifier.predict(X_train)
train_acc = accuracy_score(Y_train, X_train_prediction)

X_test_prediction = classifier.predict(X_test)
test_acc = accuracy_score(Y_test, X_test_prediction)

print(f"✅ Training Accuracy: {train_acc:.2f}")
print(f"✅ Test Accuracy: {test_acc:.2f}")

# 7. Save model + scaler together  for streamlit one

with open("diabetes_model.pkl", "wb") as f:
    pickle.dump((scaler, classifier), f)

print("🎉 Model and scaler saved as diabetes_model.pkl")

