import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import  accuracy_score

wine=pd.read_csv(r"C:\Python311\projects in ml\random forest\winequality-red.csv")
#print(wine.head())
#print(wine.isnull().sum())
X=wine.drop(columns="quality",axis=1)
y=wine["quality"].apply(lambda x: 1 if x>=7 else 0)


sns.catplot(x="quality",data=wine,kind="count")
plt.show()
plot =plt.figure(figsize=(10,6))    
sns.heatmap(wine.corr(),cmap="Blues",annot=True)
plt.show()

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=3)
model=RandomForestClassifier()       
model.fit(X_train,y_train)  

X_train_pred=model.predict(X_train)
train_accuracy=accuracy_score(X_train_pred,y_train)
print(train_accuracy)

X_test_pred=model.predict(X_test)
test_accuracy=accuracy_score(X_test_pred,y_test)
print(test_accuracy)

X_new=(6.7,0.58,0.08,1.8,0.09699999999999999,15.0,65.0,0.9959,3.28,0.54,9.2)
new_numpy=np.asarray(X_new)
reshaped=new_numpy.reshape(1,-1)
prediction=model.predict(reshaped)
print(prediction)
if (prediction[0]==1):
    print("Good Quality Wine")
else:
    print("Poor Quality Wine")

    