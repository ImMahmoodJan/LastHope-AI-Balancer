import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# 1. Load and Preprocess
df = pd.read_csv('data/combat_logs.csv')
X = df.drop('survived', axis=1)
y = df['survived']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 2. Train (Random Forest)
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# 3. Output Results
y_pred = model.predict(X_val)
print(f"Validation Accuracy: {accuracy_score(y_val, y_pred):.4f}")

# 4. Save
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/combat_model.pkl')
print("Model saved to models/combat_model.pkl")