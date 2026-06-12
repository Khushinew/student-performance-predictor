import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

# =========================
# LOAD DATA
# =========================

file_path = r"data\StudentsPerformance.csv"

data = pd.read_csv(file_path)

# =========================
# CREATE TARGET VARIABLE
# =========================

data["average_score"] = (
    data["math score"]
    + data["reading score"]
    + data["writing score"]
) / 3

# =========================
# ENCODE FEATURES
# =========================

# Binary columns

data["gender"] = data["gender"].map({
    "female": 0,
    "male": 1
})

data["lunch"] = data["lunch"].map({
    "standard": 0,
    "free/reduced": 1
})

data["test preparation course"] = data[
    "test preparation course"
].map({
    "none": 0,
    "completed": 1
})

# Multi-category columns

data = pd.get_dummies(
    data,
    columns=[
        "race/ethnicity",
        "parental level of education"
    ],
    drop_first=True
)

# =========================
# SELECT FEATURES
# =========================

feature_cols = [
    col for col in data.columns
    if col not in [
        "math score",
        "reading score",
        "writing score",
        "average_score"
    ]
]

X = data[feature_cols]
y = data["average_score"]

# =========================
# TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=1
)

# =========================
# TRAIN MODEL
# =========================
dt_model = DecisionTreeRegressor(random_state=1)

dt_model.fit(X_train, y_train)

# =========================
# PREDICT
# =========================

dt_predictions = dt_model.predict(X_test)

# =========================
# EVALUATE
# =========================

mae = mean_absolute_error(
    y_test,
    dt_predictions
)

print("Decision Tree MAE:", mae)

# =========================
# SAMPLE PREDICTIONS
# =========================

for actual, predicted in zip(y_test.head(), dt_predictions[:5]):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\nDecision Tree Feature Importances:")
for feature, importance in zip(X.columns, dt_model.feature_importances_):
    print(f"{feature}: {importance:.4f}")


print("----------------")
print()


# For Linear Regression



print("----------------")
\
lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_predictions)

print("Linear Regression MAE:", lr_mae)

for actual, predicted in zip(y_test.head(), lr_predictions[:5]):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\nFeature Importance:")

for feature, coef in zip(X.columns, lr_model.coef_):
    print(f"{feature}: {coef:.2f}")