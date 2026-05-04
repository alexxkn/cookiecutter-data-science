import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "UCI_Credit_Card.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model_v1.pkl")

TARGET_COLUMN = "default.payment.next.month"
DROP_COLUMNS = ["ID"]


df = pd.read_csv(DATA_PATH)

def train_model():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Оценка качества модели:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    artifact = {
        "model": model,
        "feature_names": feature_names,
        "model_version": "v1"
    }

    joblib.dump(artifact, MODEL_PATH)

    print(f"Модель сохранена в файл: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
