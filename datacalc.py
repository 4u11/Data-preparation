import pandas as pd

train_data = pd.read_csv('train.csv')

missing_percentage = (train_data.isnull().sum() / len(train_data)) * 100
print(missing_percentage.round(2))