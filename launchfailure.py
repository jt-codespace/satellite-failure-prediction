#import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve

#create dataset
data = {
    'Fuel': [90, 80, 60, 30, 50, 39, 55, 88],
    'Temp': [35, 30, 40, 90, 60, 90, 88, 76],
    'Radiation': [20, 85, 35, 67, 95, 65, 95, 57],
    'Status': [1, 0, 1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(data)
#input and output
x = df[['Fuel','Temp','Radiation']]
y = df['Status']

#training and testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)

#random forest model
model = RandomForestClassifier()
model.fit(x_train, y_train)

#prediction
pred = model.predict(x_test)
#accuracy
print("Accuracy: ", accuracy_score(y_test, pred)*100)
print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))
#roc curve
prob = model.predict_proba(x_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, prob)

plt.plot(fpr, tpr)
plt.title("Roc Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.show()