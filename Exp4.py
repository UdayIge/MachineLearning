import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Sample dataset with multiple features
data = {
    'Area (sq ft)': [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000, 3500],
    'Bedrooms':     [2,    2,    3,    3,    3,    4,    4,    4,    5,    5],
    'House Age':    [10,   8,    7,    6,    5,    4,    3,    3,    2,    1],
    'Price ($)':    [200000, 240000, 280000, 310000, 330000, 355000, 390000, 410000, 430000, 460000]
}

df = pd.DataFrame(data)

# Features and target
X = df[['Area (sq ft)', 'Bedrooms', 'House Age']]
y = df['Price ($)']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Output model parameters
print("Intercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef}")

# Evaluate
if len(y_test) > 1:
    print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))
else:
    print("Not enough test samples to calculate R2 score.")

# Visualizing predictions vs actual (optional for multiple regression)
plt.scatter(y_test, y_pred, color='green')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Multiple Linear Regression - Actual vs Predicted')
plt.grid(True)
plt.show()
