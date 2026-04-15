import statsmodels.api as sm
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Ordinary Least Squares (OLS) regression
# data set: train.csv
# contains 2 variables x, y
# x: independent variable (predictor)
# y: dependent variable (response)
data = pd.read_csv('train.csv')
x = data['x'].tolist()
y = data['y'].tolist()

# add a constant term
# In linear regression the equation includes an Intercept term (b suffix 0)
x = sm.add_constant(x)

# perform OLS regression
result = sm.OLS(y, x).fit()
#print(result.summary())

# visualize regression line
plt.scatter(data['x'], data['y'], color='blue', label='Data points')
x_range = np.linspace(data['x'].min(), data['x'].max(), 100)
# y = mx + b
# y = predicted value (dependent var)
# x = input value (independent var)
# m = slope of the line (how much y changes when x changes)
# b = the intercept (value of y when x = 0)
y_pred = result.params[0] + result.params[1] * x_range
plt.plot(x_range, y_pred, color='red', label='Regression line')
plt.xlabel('Indepedent Var(x)')
plt.ylabel('Dependent Var(y)')
plt.title('OLS Regression Fit')
plt.legend()
plt.show()
