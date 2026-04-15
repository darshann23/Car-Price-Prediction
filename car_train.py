# car_train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import pickle

# Step 1: Create dataset
data = {
    'Year': [2015,2016,2017,2018,2019,2020,2021,2014,2013,2022,2018,2019,2020],
    'Present_Price': [5,6,7,8,9,10,12,4,3,15,7.5,8.5,11],
    'Kms_Driven': [50000,40000,30000,20000,15000,10000,5000,60000,70000,3000,25000,18000,9000],
    'Fuel_Type': [0,1,1,0,1,0,1,0,1,1,0,1,0],  # 0=Petrol, 1=Diesel
    'Owner': [0,0,0,0,1,0,0,1,2,0,0,1,0],
    'Selling_Price': [3,4,5,6,7,8,10,2,1.5,12,6.5,7.5,9]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# Step 2: Split data
X = df[['Year','Present_Price','Kms_Driven','Fuel_Type','Owner']]
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 3: Train model
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Step 4: Test accuracy
pred = model.predict(X_test)
score = r2_score(y_test, pred)

print("Model R2 Score:", score)

# Step 5: Save model
pickle.dump(model, open("car_model.pkl", "wb"))

print("Model saved as car_model.pkl")