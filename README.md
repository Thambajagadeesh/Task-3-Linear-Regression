# House Price Prediction Using Linear Regression

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Linear%20Regression-green)

## Project Overview

This project implements Simple and Multiple Linear Regression models to predict residential property prices based on housing characteristics.

The project demonstrates an end-to-end machine learning workflow, including data exploration, preprocessing, feature engineering, model training, performance evaluation and data visualization.

Developed as part of Task 3 of the Artificial Intelligence and Machine Learning Internship at Elevate Labs.

## Project Objectives

- Understand and implement Linear Regression algorithms.
- Perform data cleaning and preprocessing.
- Transform categorical variables into numerical features.
- Implement Simple and Multiple Linear Regression.
- Evaluate model performance using regression metrics.
- Visualize prediction results and residual errors.
- Interpret model coefficients and compare model performance.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Scikit-learn | Model training and evaluation |
| VS Code | Development environment |
| Git and GitHub | Version control |

## Dataset Description

The Housing dataset contains residential property characteristics used to predict house prices.

| Feature | Description |
|---|---|
| price | Target variable representing house price |
| area | Total property area |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| stories | Number of floors |
| mainroad | Main road accessibility |
| guestroom | Guest room availability |
| basement | Basement availability |
| hotwaterheating | Hot water heating facility |
| airconditioning | Air conditioning availability |
| parking | Number of parking spaces |
| prefarea | Preferred residential area |
| furnishingstatus | Furnishing condition |

## Machine Learning Workflow

1. Dataset importing and exploration
2. Missing value and duplicate handling
3. Data validation
4. Binary and One-Hot Encoding
5. Feature and target selection
6. Train-test split
7. Simple Linear Regression
8. Multiple Linear Regression
9. Model performance evaluation
10. Regression visualization
11. Coefficient interpretation
12. Results exporting

## Model Implementation

### Simple Linear Regression

Predicts house prices using property area as the independent variable.

### Multiple Linear Regression

Predicts house prices using multiple property characteristics, including numerical and encoded categorical features.

Both models use the same 80:20 training and testing split with a random state of 42 to ensure reproducibility and consistent comparison.

## Evaluation Metrics

The models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-Squared Score (R²)

Detailed evaluation results are available in `results/model_evaluation.csv` after successful execution.

## Data Visualizations

### Simple Linear Regression

![Simple Regression](visualizations/simple_regression.png)

### Actual vs Predicted Prices

![Actual vs Predicted](visualizations/actual_vs_predicted.png)

### Residual Analysis

![Residual Plot](visualizations/residual_plot.png)

### Model Performance Comparison

![Model Comparison](visualizations/model_comparison.png)

## Project Structure

```text
Task-3-Linear-Regression/
├── dataset/
│   └── Housing.csv
├── visualizations/
│   ├── simple_regression.png
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   └── model_comparison.png
├── results/
│   ├── model_evaluation.csv
│   ├── feature_coefficients.csv
│   ├── simple_predictions.csv
│   └── multiple_predictions.csv
├── linear_regression.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/Thambajagadeesh/Task-3-Linear-Regression.git
cd Task-3-Linear-Regression
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Execute the project:

```bash
python linear_regression.py
```

## Key Learning Outcomes

- Supervised machine learning fundamentals
- Simple and Multiple Linear Regression
- Categorical data encoding
- Feature selection and data preparation
- Model training and testing
- Regression performance evaluation
- Residual analysis
- Feature coefficient interpretation
- GitHub project documentation

## Conclusion

This project demonstrates the application of Linear Regression to a real-world house price prediction problem. It provides a comparative analysis of single-feature and multiple-feature regression models using consistent evaluation metrics and visualizations.

## Author

**Thamba Jagadeesh**

AI & ML Intern — Elevate Labs

B.Tech — Computer Science and Engineering

GitHub: [Thambajagadeesh](https://github.com/Thambajagadeesh)

---

*Task 03 | Linear Regression | AI & ML Internship*