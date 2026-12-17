import joblib, sklearn, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student-por.csv", sep=";")  # keep the file in this folder
df = df.fillna(df.median(numeric_only=True))
df = pd.get_dummies(df, drop_first=True, dtype=int)
X, Y = df.drop("G3", axis=1), df["G3"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

tf.random.set_seed(42)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1)])
model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
model.fit(X_train, Y_train, epochs=100, batch_size=16, validation_split=0.2)
p = model.predict(X_test).ravel()
print("Test MAE:", mean_absolute_error(Y_test, p), "R2:", r2_score(Y_test, p))

model.save("model.keras")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "columns.pkl")
with open("requirements.txt", "w") as f:
    f.write(f"flask\ngunicorn\ntensorflow=={tf.__version__}\nscikit-learn=={sklearn.__version__}\n"
            f"numpy=={np.__version__}\njoblib=={joblib.__version__}\n")
