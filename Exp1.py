# from sklearn.datasets import load_iris
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import accuracy_score
# import pandas as pd

# iris=load_iris()
# X=iris.data
# y=iris.target

# print(iris.feature_names)

# print(iris.target_names)

# df=pd.DataFrame(iris.data,columns=iris.feature_names)
# df['iris_labels']=iris.target


# X_train,X_test,y_train,y_test=train_test_split(X,y,train_size=0.8,random_state=41)

# knn=KNeighborsClassifier(n_neighbors=3)

# knn.fit(X_train,y_train)

# y_pred=knn.predict (X_test)

# c = np.array((y_test, y_pred))
# c = np.transpose(c)
# df1=pd.DataFrame (c,columns=['Actual_output', 'Predicted_output'])
# a=df1[df1 ['Actual_output']!=df1 ['Predicted_output']]
# print(a)
# accuracy_score(y_test,y_pred)

from sklearn.datasets import load_iris
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Display feature names and target names
print("Feature Names:", iris.feature_names)
print("Target Names:", iris.target_names)

# Create a DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df['iris_labels'] = iris.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=41)

# KNN Classifier
knn = KNeighborsClassifier(n_neighbors=3)

# Train the model
knn.fit(X_train, y_train)

# Predict on test set
y_pred = knn.predict(X_test)

# Displaying accuracy score
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy of the KNN model:", accuracy)

# Comparing Actual vs Predicted values
comparison = pd.DataFrame({"Actual Output": y_test, "Predicted Output": y_pred})
print("\nComparison of Actual vs Predicted Outputs:")
print(comparison.head())

# Highlight where predictions are wrong
wrong_predictions = comparison[comparison['Actual Output'] != comparison['Predicted Output']]
print("\nNumber of wrong predictions:", wrong_predictions.shape[0])
