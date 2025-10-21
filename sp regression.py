# -*- coding: utf-8 -*-
"""
Spyder Editor

Poverty analysis using economic information per county of US.
"""

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import make_scorer
import statsmodels.api as sm

file_path = os.path.abspath(__file__)
file_dir = os.path.dirname(file_path)
os.chdir(file_dir)

# %% load
# data source from Open Intro Statistics 
# https://www.openintro.org/book/statdata/index.php?data=cc

county_data = pd.read_csv(os.path.join('data','csv',"county.csv"))

# %% explore

# check manually the data to assess interesting variables
print(county_data.columns)
pd.set_option('display.max_columns', None)
county_data.describe()
sns.pairplot(county_data)

# %% chosen

num_features = ['multi_unit', 'unemployment_rate', 'per_capita_income', 'median_hh_income']
cat_features = ['metro','median_edu']

# %% missing_values

# there are some missing values found in the 'count' information
county_data.isna().sum()
df0 = county_data.dropna(axis=0, subset=num_features+cat_features)

# %% select X and Y and divide training and test sets

X = df0[num_features+cat_features].copy()
y = df0['poverty']


X_train, X_test, y_train, y_test = train_test_split(X, y )

# %% pipeline_spline 

# Design and fitting of the model using splines

process_columns = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=2, degree=3), num_features),
        ("one_hot_encoder", OneHotEncoder(drop="first", handle_unknown='ignore'), cat_features)
    ])

model_sp = make_pipeline(
    process_columns,
    LinearRegression()
    )

print("Score: ", model_sp.fit(X_train, y_train).score(X_test, y_test))
# %% analyze

# Train again the model using stasmodels for analysis purposes.
# We check the p values and confidence intervals to further improve the model
# with dimension reduction

X_trans = model_sp.named_steps['columntransformer'].transform(X_train)
feature_names = model_sp.named_steps['columntransformer'].get_feature_names_out()
X_df = pd.DataFrame(X_trans, columns=feature_names, index=X_train.index)

X_df = sm.add_constant(X_df)
ols = sm.OLS(y_train, X_df).fit()
print(ols.summary())

# %% retraining

# After analysis, found out that median education and multi unit ratio were 
# not relevant.
# Retraining the model without them, which can improve the robustness and
# generalization of the model, as well as reduce variance with the outcome

num_features = [ 'unemployment_rate', 'per_capita_income', 'median_hh_income']
cat_features = ['metro']

process_columns = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=2, degree=3), num_features),
        ("one_hot_encoder", OneHotEncoder(drop="first", handle_unknown='ignore'), cat_features)
    ])

model_sp = make_pipeline(
    process_columns,
    LinearRegression()
    )

X_train = X_train[num_features+cat_features]
X_test = X_test[num_features+cat_features]

print("Score: ", model_sp.fit(X_train, y_train).score(X_test, y_test))

# %% evaluate

# Use the R2 score and AIC to evaluate the model
# (After the dimension reduction the R2 drop around .05)

def aic_score(y, y_pred):
    n = len(y)
    resid = y - y_pred
    sse = np.sum(resid ** 2)
    k = X.shape[1] + 1  # num params + intercept
    aic = n * np.log(sse / n) + 2 * k
    return -aic  # sklearn maximizes score, so we invert it

scoring = {
    'r2': 'r2',
    'aic': make_scorer(aic_score)
}

cv_results = cross_validate(model_sp, X, y, cv=5, scoring=scoring)
print("R2 scores: ", cv_results['test_r2'])
print("AIC scores: ", cv_results['test_aic'])

# %% check_predictions

# Visually assess that the prediction is following the real values

plt.figure()
y_pred = model_sp.predict(X_test)
sns.scatterplot({'pred':y_pred, 'real':y_test}, x='pred', y='real')
sns.lineplot(x=np.linspace(0, 50), y=np.linspace(0, 50), color='red', ls='-.')
plt.title("Confluence of Predictions and Real Values")
plt.show()
# %% check_residuals

# Analyze if the residuals show any remanent pattern
# or they are not consistent trough time

plt.figure()
sns.scatterplot(x=y_test, y=(y_test - y_pred))
plt.axhline(0, color='red', ls="--")
plt.title("Residuals of the model")
plt.xlabel("Real Value")
plt.ylabel("Residual")
plt.show()

