import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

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

model = LinearRegression()

model.fit(X_train, y_train)

# =========================
# PREDICT
# =========================

predictions = model.predict(X_test)

# =========================
# EVALUATE
# =========================

mae = mean_absolute_error(
    y_test,
    predictions
)

print("Mean Absolute Error:", mae)

# =========================
# SAMPLE PREDICTIONS
# =========================

print("\nFirst 5 Predictions:")
print(predictions[:5])

print("\nActual Values:")
print(y_test.head().values)