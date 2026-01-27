from preprocessor import df
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score


# print(df)

X = df['cleaned_content']
y = df['sentiment']

# print(X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)


models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000, solver='saga'),
    "Support Vector Machine": LinearSVC(class_weight="balanced")
}

model_results = {}

for name, model in models.items():
    print(f"Training {name} model.....")
    try:
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=3000, max_df=0.7, min_df=5)),
            ('classifier', model)
        ])

        pipeline.fit(X_train, y_train)
        print(f"{name} model trained successfully.")

        y_pred = pipeline.predict(X_test)

        # Evaluate the model

        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        report = classification_report(y_test, y_pred)

        model_results[name] = {
            "model": pipeline,
            "accuracy": accuracy,
            "f1_score": f1,
            "classificaition_report": report
        }

    except Exception as e:
        print(f"Error training the model or evaluating the model {name}: {e}")

print("All models are trained successfully..")











