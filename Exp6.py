# import numpy as np
# import pandas as pd
# from sklearn.model_selection import KFold, cross_val_score
# from sklearn.linear_model import LinearRegression
# from sklearn.datasets import fetch_california_housing

# # Load real-world regression dataset
# data = fetch_california_housing(as_frame=True)
# X = data.data[['MedInc', 'AveRooms']]  # using two features
# y = data.target

# # Model
# model = LinearRegression()

# # Apply K-Fold CV
# kf = KFold(n_splits=5, shuffle=True, random_state=42)
# scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

# print("R2 scores for each fold:", scores)
# print("Average R2 score:", np.mean(scores))
# print("Standard deviation of R2 scores:", np.std(scores))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing

# Load real-world regression dataset
data = fetch_california_housing(as_frame=True)
X = data.data[['MedInc', 'AveRooms']]  # using two features
y = data.target

# Model
model = LinearRegression()

# Apply K-Fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

print("R2 scores for each fold:", scores)
print("Average R2 score:", np.mean(scores))

# Plot R2 score vs Fold number
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(scores) + 1), scores, marker='o', linestyle='-', color='blue')
plt.title('R² Score vs Fold Number (K-Fold Cross Validation)')
plt.xlabel('Fold Number')
plt.ylabel('R² Score')
plt.xticks(range(1, len(scores) + 1))
plt.grid(True)
plt.show()
