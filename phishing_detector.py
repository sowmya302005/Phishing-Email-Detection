import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, confusion_matrix


# Load Dataset
data = pd.read_csv("emails.csv")


# Features and Labels
X = data["text"]

y = data["label"]


# Convert text into numbers
vectorizer = CountVectorizer()

X_vectorized = vectorizer.fit_transform(X)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.3,
    random_state=42
)


# Train Model
model = MultinomialNB()

model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# Confusion Matrix
print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# Test Custom Email
print("\n----- EMAIL TESTER -----")

email = input("Enter an email message: ")

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)


print("\nPrediction:", prediction[0])