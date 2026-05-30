import os
import pandas as pd
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import preprocess_text, preprocess_batch

DATA_PATH = 'data/reviews.csv'
MODEL_PATH = 'model/sentiment_pipeline.pkl'


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'label'])
    df['text'] = df['text'].astype(str).str.strip()
    df = df[df['text'] != '']
    print(f"Загружено {len(df)} строк")
    print(df['label'].value_counts())
    return df


def build_pipeline() -> Pipeline:
    return Pipeline([
        ('preprocess', FunctionTransformer(preprocess_batch, validate=False)),
        ('tfidf', TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.90,
            max_features=10000,
            sublinear_tf=True,
        )),
        ('clf', LogisticRegression(
            C=1.0,
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
        )),
    ])


def train_and_evaluate(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nТочность на тестовой выборке: {acc:.4f}")
    print("\nОтчёт классификации:")
    print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))
    print("Матрица ошибок:")
    print(confusion_matrix(y_test, y_pred, labels=['negative', 'neutral', 'positive']))

    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\nКросс-валидация (cv=5): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return acc


def save_model(pipeline, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"\nМодель сохранена: {path}")


def main():
    df = load_data(DATA_PATH)

    X = df['text'].tolist()
    y = df['label'].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nОбучающая выборка: {len(X_train)}, тестовая: {len(X_test)}")

    pipeline = build_pipeline()
    train_and_evaluate(pipeline, X_train, X_test, y_train, y_test)
    save_model(pipeline, MODEL_PATH)

    print("\nПроверка сохранённой модели:")
    loaded = joblib.load(MODEL_PATH)
    tests = [
        ("Отличный товар, очень доволен!", "positive"),
        ("Ужасное качество, не покупайте", "negative"),
        ("Нормальный товар, пришёл вовремя", "neutral"),
    ]
    for text, expected in tests:
        pred = loaded.predict([text])[0]
        conf = loaded.predict_proba([text])[0].max()
        status = "OK" if pred == expected else "MISS"
        print(f"  [{status}] '{text[:40]}' → {pred} ({conf:.2%})")


if __name__ == '__main__':
    main()
