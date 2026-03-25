import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("./dataset/housing.csv")

# Drop non-numeric column
df = df.drop("Address", axis=1)

# Features (X) and target (y)
X = df.drop("Price", axis=1)
y = df["Price"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Show one prediction
print("Sample prediction:", predictions[0])
print("Actual value:", y_test.iloc[0])