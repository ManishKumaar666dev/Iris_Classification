# Iris Flower Classification

A machine learning project that predicts the species of iris flowers using the Logistic Regression algorithm based on their physical measurements.

## Overview

This project implements a supervised machine learning model to classify iris flowers into three species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

It uses sepal and petal measurements to train and evaluate the classification model.

## Tech Stack

- **Language:** Python
- **Libraries:** Pandas, Matplotlib, Scikit-learn
- **Algorithm:** Logistic Regression

## Dataset

The `iris.csv` dataset contains 150 samples with the following features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width
- Species (Target)

## Workflow

1. Load and explore the dataset.
2. Visualize flower measurements.
3. Encode categorical labels.
4. Split data into training and testing sets (80:20).
5. Train the Logistic Regression model.
6. Predict flower species and evaluate performance using accuracy, confusion matrix, and classification report.

## Project Structure

```text
Iris_Classification/
├── iris.csv
├── iris_classification.py
└── README.md
```

## Installation & Execution

**1. Clone the repository**

```bash
git clone https://github.com/ManishKumaar666dev/Iris_Classification.git
```

**2. Install dependencies**

```bash
pip install pandas matplotlib scikit-learn
```

**3. Run the project**

```bash
python iris_classification.py
```

## Future Enhancements

- Compare multiple classification algorithms.
- Improve model performance.
- Develop an interactive prediction interface.
