# Poverty Prediction Using Economic Indicators

Small statistical modeling project exploring the relationship between economic indicators and poverty rates across US counties.

The project uses publicly available county-level socioeconomic data to build a regression model that predicts poverty levels based on demographic and economic features.

## Dataset

The dataset comes from the OpenIntro Statistics data repository:

- County-level economic and demographic indicators
- Includes variables such as income, unemployment rate, education level, and urbanization indicators

Source: OpenIntro Statistics – County dataset

## Project Workflow

The analysis follows a typical applied data science workflow:

1. Load and explore the dataset
2. Select relevant numerical and categorical features
3. Handle missing values
4. Train a regression model using a preprocessing pipeline
5. Analyze statistical significance of features
6. Perform feature selection and retrain the model
7. Evaluate performance using cross-validation
8. Inspect predictions and residuals visually

## Feature Engineering

Numerical variables are transformed using spline basis functions via  
:contentReference[oaicite:0]{index=0}’s `SplineTransformer`.

This allows the model to capture potential **non-linear relationships** between economic indicators and poverty rates.

Categorical variables are encoded using one-hot encoding.

## Modeling

The main model is a **linear regression model** trained through a preprocessing pipeline combining:

- spline transformation for numerical features
- one-hot encoding for categorical features

The pipeline ensures consistent preprocessing during training and evaluation.

## Statistical Analysis

To better understand feature importance and statistical significance, the transformed dataset is analyzed using  
:contentReference[oaicite:1]{index=1}.

The OLS summary is used to examine:

- p-values
- confidence intervals
- feature relevance

This analysis guides a **feature reduction step** to simplify the model and improve robustness.

## Evaluation

Model performance is evaluated using:

- **R² score**
- **Akaike Information Criterion (AIC)**

Cross-validation is performed to assess model stability across different splits of the data.

## Visualization

Two visual diagnostics are included:

- Predicted vs real values scatter plot
- Residual analysis to detect patterns or heteroscedasticity

<img width="382" height="282" alt="image" src="https://github.com/user-attachments/assets/f332ba0b-a9b5-4f52-9681-30bc903ae331" />

These visual checks help assess whether the model assumptions are reasonably satisfied.

## Technologies Used

- Python
- pandas
- numpy
- scikit-learn
- statsmodels
- seaborn
- matplotlib

## Purpose of the Project

This project demonstrates:

- regression modeling workflows
- feature engineering with spline transformations
- statistical model interpretation
- model evaluation with multiple metrics
