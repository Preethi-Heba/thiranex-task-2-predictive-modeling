# Task 2: Predictive Modeling Using Machine Learning

## Project Overview
This project applies supervised machine learning techniques to the Supermarket Sales dataset to predict customer ratings and evaluate model performance.

## Objectives
- Build predictive models using machine learning.
- Train and test models using a train-test split.
- Evaluate model performance using suitable metrics.
- Visualize model performance.

## Dataset
The project uses the Supermarket Sales dataset.

- 1,000 records
- 17 original columns
- Target variable for classification: High Rating
- Target variable for regression: Rating

For classification, ratings of 8 or above are labelled as High Rating (1), while ratings below 8 are labelled as (0).

## Algorithms Used

### Classification
- Random Forest Classifier

### Regression
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

## Model Evaluation

### Classification Results
- Accuracy: 64.5%
- ROC-AUC: 0.535

The classification model showed limited ability to identify high customer ratings.

### Regression Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.532 | 1.767 | -0.018 |
| Decision Tree | 2.020 | 2.468 | -0.986 |
| Random Forest | 1.564 | 1.846 | -0.111 |

Linear Regression achieved the lowest prediction error among the three regression models. However, all models had negative R² scores, indicating limited predictive performance.

## Visualizations
The project includes:
- Confusion Matrix
- ROC Curve
- Regression MAE Comparison

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Project Structure

```text
Task 2/
├── data/
│   └── supermarket_sales.csv
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── regression_comparison.png
│   └── regression_results.csv
├── model.py
├── regression_model.py
└── README.md
```

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Run classification:

```bash
python3 model.py
```

Run regression:

```bash
python3 regression_model.py
```

## Conclusion
This project demonstrates the implementation and evaluation of classification and regression algorithms. The results highlight the importance of selecting relevant features and evaluating models using multiple performance metrics.