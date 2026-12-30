# ML Final Project Predicting Fire Radiative Power From a Dataset and Comparing Results From Various Models


# Project information
For this project, I completed an initial data exploration, chose correlated features, and then tested the prediction of the Fire Radiative Power (FRP). 

I then ran and compared the prediction results from a variety of models such as linear regression, polynomial regression, AdaBoosting methods, random forest, Convolutional Neural Networks, K-nearest neighbors, Bayesian ridge regression, L1 and L2 regularization methods for regression, and completed hyperparameter tuning. All the results and graphs are in the Jupyter Notebook. 

There is a report that went with this but I am not 100% sure that I can upload it here as we only had permissions to upload the code! Please send me a message if you are interested in reading the report. 


# Running instructions
To run the Jupyter Notebook, you will need access to Python 3 and the ability to run .ipynb files in a notebook. 

The dataset is publically available here [Kaggle Global Wildfire Active Fire Detections Data](https://www.kaggle.com/datasets/blixture/global-wildfire-active-fire-detections-nasa-firms)

Only the active_fires.csv file is needed, and it must be in the same file directory as the notebook is. 

All these libraries must be supported
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.model_selection import (train_test_split, GridSearchCV, cross_validate)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from sklearn.linear_model import (LinearRegression, BayesianRidge, Lasso, Ridge)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Flatten, Dense

tf.keras.utils.set_random_seed(42)

These libraries can be installed using the command:
python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn tensorflow notebook

42 random_seed will keep the runs the same. 

Then, you can reset and run all the cells in order in the kernel. 
