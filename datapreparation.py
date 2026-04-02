import pandas as pd
train_data = pd.read_csv('train.csv')

#Today, this dataset is to predict passengers that survived the shipwreck based on the attributes; age,gender,ticket class, etc)

#Data Cleaning
#Since Age column has around 20% of missing values, we will fill the missing with the median

train_data['Age'].fillna(train_data['Age'].median(), inplace=True)

#For the cabin coulumn, its way to much missing so we just drop it
train_data.drop('Cabin', axis=1, inplace=True)

#Data Transformation

#Well since SEX is only male and female (according to the data) so just convert it to 0 and 1
train_data['Sex'] = train_data['Sex'].map({'male': 0, 'female': 1})

#Data Reduction
#Some data is not contributes to predicting surviveal, so lets just drop it
train_data.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

#Data Splitting
#Last but not least, before training a model, we should isolate the target variable (survival), and split the data into features
from sklearn.model_selection import train_test_split
#To separate features(X) and target (Y)
X = train_data.drop('Survived', axis=1)
y = train_data['Survived']

#Split the data (80% for training and 20% for validation)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

#Now the messy CSV file has been tranformed into X_Train, a purely numerical,scaled also clean data ready for training.