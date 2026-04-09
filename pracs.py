# =========================
# PRACTICAL 2 - LINEAR REGRESSION
# =========================

# Q1 - Diabetes Dataset (Single Feature)
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

diabetes = load_diabetes()
x = diabetes.data[:, [2]]
y = diabetes.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

plt.scatter(x_test, y_test)
plt.plot(x_test, y_pred)
plt.show()

print(model.coef_, model.intercept_, r2_score(y_test, y_pred), mean_squared_error(y_test, y_pred))


# Q2 - California Housing
import pandas as pd
from sklearn.datasets import fetch_california_housing

california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['target'] = california.target

x = df[['MedInc']]
y = df['target']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

plt.scatter(x_test, y_test)
plt.plot(x_test, y_pred)
plt.show()


# Q3 - Full Features Diabetes
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df['target'] = diabetes.target

x = df.drop('target', axis=1)
y = df['target']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print(r2_score(y_test, y_pred))


# =========================
# PRACTICAL 3 - KNN
# =========================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Q1
df = pd.read_csv("Smarket data.csv")
x = df[['Lag1','Lag2','Lag3','Lag4','Lag5','Volume']]
y = df['Direction'].map({'Up':1,'Down':0})

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)

print(accuracy_score(y_test, model.predict(x_test)))


# Q3 - Iris
from sklearn.datasets import load_iris

iris = load_iris()
x = iris.data
y = iris.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)

print(accuracy_score(y_test, model.predict(x_test)))


# =========================
# PRACTICAL 4 - MODEL EVALUATION
# =========================

from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier

x, y = make_classification(n_samples=1000, n_features=20)

x_train, x_test, y_train, y_test = train_test_split(x, y)

boost = AdaBoostClassifier()
bag = BaggingClassifier()
rf = RandomForestClassifier()

boost.fit(x_train, y_train)
bag.fit(x_train, y_train)
rf.fit(x_train, y_train)

print(accuracy_score(y_test, boost.predict(x_test)))
print(accuracy_score(y_test, bag.predict(x_test)))
print(accuracy_score(y_test, rf.predict(x_test)))


# =========================
# PRACTICAL 5 - METRICS
# =========================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

x, y = make_classification(n_samples=1000, n_features=20)

x_train, x_test, y_train, y_test = train_test_split(x, y)

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print(confusion_matrix(y_test, y_pred))
print(precision_score(y_test, y_pred))
print(recall_score(y_test, y_pred))
print(f1_score(y_test, y_pred))


# =========================
# PRACTICAL 6 - CROSS VALIDATION
# =========================

from sklearn.model_selection import KFold

X = [[1,2],[2,3],[3,4],[4,5]]
y = [0,0,1,1]

kf = KFold(n_splits=2)

for train, test in kf.split(X):
    print(train, test)


# =========================
# PRACTICAL 7 - SVM
# =========================

from sklearn import svm
import numpy as np

x = np.array([[1,2],[5,8],[1.5,1.8],[8,8]])
y = [0,1,0,1]

model = svm.SVC(kernel='linear')
model.fit(x, y)

print(model.predict([[2,3]]))


# =========================
# PRACTICAL 8 - NEURAL NETWORK
# =========================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

iris = load_iris()
x = iris.data
y = to_categorical(iris.target)

x_train, x_test, y_train, y_test = train_test_split(x, y)

model = Sequential([
    Dense(10, activation='relu', input_shape=(4,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(x_train, y_train, epochs=20)

print(model.evaluate(x_test, y_test))
