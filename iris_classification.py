import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# Dataset
df = pd.read_csv("iris.csv")
print("First 5 rows of dataset:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())

#Data Visualization
plt.figure()
for species in df["Species"].unique():
    subset = df[df["Species"] == species]
    plt.scatter(subset["SepalLengthCm"],
                subset["PetalLengthCm"],
                label=species)

plt.xlabel("Sepal Length cm")
plt.ylabel("Petal Length cm")
plt.title("Iris Data Visualization")
plt.legend()
plt.show()

#Prepare Data
x = df.drop("Species", axis=1)
y = df["Species"]

# Convert categorical labels into numbers
le = LabelEncoder()
y = le.fit_transform(y)

#Split Dataset
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Train Model
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)


# Make Predictions
y_pred = model.predict(x_test)

#Evaluate Model
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#Confusion Matrix Visualization
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.show()