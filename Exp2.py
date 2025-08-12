# Importing necessary libraries
import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
diabetes = datasets.load_diabetes()

# Creating dataframe
column_name = diabetes.feature_names
df_diabetes = pd.DataFrame(diabetes.data, columns=column_name)

# Display first few rows
print(df_diabetes.head())

print("Old shape:", df_diabetes.shape)

# Boxplot for "bmi" column (Before removing outliers)
plt.boxplot(df_diabetes["bmi"])
plt.title("Boxplot Before Outlier Removal")
plt.show()

# Scatter plot before outlier removal
plt.scatter(df_diabetes.index, df_diabetes["bmi"], color='blue', label='Data points')
plt.title("Scatter Plot Before Outlier Removal")
plt.xlabel("Index")
plt.ylabel("BMI")
plt.legend()
plt.show()

# IQR calculation
Q1 = df_diabetes["bmi"].quantile(0.25)
Q3 = df_diabetes["bmi"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Detecting outliers
outliers = df_diabetes[(df_diabetes["bmi"] < lower) | (df_diabetes["bmi"] > upper)]

# Display outliers before removing
print("Number of outliers detected:", outliers.shape[0])

# Removing outliers
df_diabetes_cleaned = df_diabetes[(df_diabetes["bmi"] >= lower) & (df_diabetes["bmi"] <= upper)]

# Print new shape of the df after removing outliers
print("New shape after removing outliers:", df_diabetes_cleaned.shape)

# Boxplot after outlier removal
plt.boxplot(df_diabetes_cleaned["bmi"], vert=False)
plt.title("Boxplot After Outlier Removal")
plt.show()

# Scatter plot after outlier removal
plt.scatter(df_diabetes_cleaned.index, df_diabetes_cleaned["bmi"], color='green', label='Cleaned Data points')
plt.title("Scatter Plot After Outlier Removal")
plt.xlabel("Index")
plt.ylabel("BMI")
plt.legend()
plt.show()
