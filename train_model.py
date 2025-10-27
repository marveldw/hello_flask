import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import pickle

# 1️⃣ Unduh dataset contoh (dataset diabetes)
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

# 2️⃣ Pisahkan fitur dan label
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 3️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4️⃣ Buat dan fit scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5️⃣ Buat beberapa model
dt_model = DecisionTreeClassifier(random_state=42)
svc_model = SVC(probability=True, random_state=42)

# Latih model
dt_model.fit(X_train_scaled, y_train)
svc_model.fit(X_train_scaled, y_train)

# 6️⃣ Simpan model ke list (seperti di PDF)
model = [dt_model, svc_model]

# 7️⃣ Simpan ke file .pkl
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ File model.pkl dan scaler.pkl berhasil dibuat di folder ini! - train_model.py:39")
