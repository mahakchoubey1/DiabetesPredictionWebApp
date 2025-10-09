#%% md
Importing the Dependencies
#%%
from google.colab import drive
drive.mount('/content/drive')
#%%
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
#%%
# loading the diabetes dataset to a pandas DataFrame
diabetes_dataset = pd.read_csv('/content/diabetes.csv')
#%% md
Data Collection and Analysis

PIMA Diabetes Dataset
#%% md

#%%
# printing the first 5 rows of the dataset
diabetes_dataset.head()
#%%
# number of rows and Columns in this dataset
diabetes_dataset.shape
#%%
# getting the statistical measures of the data
diabetes_dataset.describe()
#%%
diabetes_dataset['Outcome'].value_counts()
#%%
sns.histplot(x=diabetes_dataset['Outcome'].values, kde=True)

#%% md
0 --> Non-Diabetic

1 --> Diabetic
#%%
diabetes_dataset.groupby('Outcome').mean()
#%%
# separating the features/data and target/labels
X = diabetes_dataset.drop(columns = 'Outcome', axis=1)
Y = diabetes_dataset['Outcome']
#%%
print(X)
#%%
print(Y)
#%% md
data is not very standardize since some col like DiabetesPedigreeFunction	j=have value in 0.345 and some have beyond 100 so need to standardize
#%% md
Data Standardization
#%%
scaler = StandardScaler()
#%%
scaler.fit(X)
#%%
standardized_data = scaler.transform(X)
#%%
print(standardized_data)
#%%
X = standardized_data
Y = diabetes_dataset['Outcome']
#%%
print(X)
print(Y)
#%% md
Train Test Split
#%%
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, stratify=Y, random_state=2)
#%%
print(X.shape, X_train.shape, X_test.shape)
#%% md
Training the Model
#%%
classifier = svm.SVC(kernel='linear')
#%%
#training the support vector Machine Classifier
classifier.fit(X_train, Y_train)
#%% md
Model Evaluation
#%% md
Accuracy Score
#%%
# accuracy score on the training data
X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
#%%
print('Accuracy score of the training data : ', training_data_accuracy)
#%%
# accuracy score on the test data
X_test_prediction = classifier.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
#%%
print('Accuracy score of the test data : ', test_data_accuracy)
#%% md
Making a Predictive System
#%%
input_data = (5,166,72,19,175,25.8,0.587,51)

# changing the input_data to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# reshape the array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

# standardize the input data
std_data = scaler.transform(input_data_reshaped)
print(std_data)

prediction = classifier.predict(std_data)
print(prediction)

if (prediction[0] == 0):
  print('The person is not diabetic')
else:
  print('The person is diabetic')
#%% md
Saving the trained model

#%%
import pickle

#%%
filename='diabetes_model.pkl'
pickle.dump(classifier,open(filename,'wb'))#writing binary  and dump is usede to save model


#%%
#loading the saved model
loader_model=pickle.load(open('trained_model.sav','rb'))# load the saved model and" rb "is reading binary

#%%
input_data = (5,166,72,19,175,25.8,0.587,51)

# changing the input_data to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# reshape the array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

# standardize the input data
##std_data = scaler.transform(input_data_reshaped)
#print(std_data)

prediction = classifier.predict(std_data)
print(prediction)

if (prediction[0] == 0):
  print('The person is not diabetic')
else:
  print('The person is diabetic')
  '''streamlit == 1.49
  .1
  pandas == 2.3
  .2
  numpy == 1.26
  .4
  scikit - learn == 1.2
  .2
  seaborn == 0.12
  .2
  matplotlib == 3.7
  .1
  pickle5 == 0.0
  .12'''