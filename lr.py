#linear regression
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

california_housing = fetch_california_housing(as_frame = True)

house_price_df = california_housing.frame

print(house_price_df.shape)
print(house_price_df.head(10))
print(house_price_df.info())
