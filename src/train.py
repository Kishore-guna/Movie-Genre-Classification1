import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv(
    "../archive/Genre Classification Dataset/train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"]
)
data = data.dropna()

# Features and Labels
X = data["DESCRIPTION"]
y = data["GENRE"]

# Convert Text to Numbers
X = data["TITLE"] + " " + data["DESCRIPTION"]
tfidf = TfidfVectorizer(
    max_features=50000,
    stop_words="english",
    ngram_range=(1,2),
    min_df=1,
    max_df=0.9,
    sublinear_tf=True
)



X_tfidf = tfidf.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
from sklearn.svm import LinearSVC

model = LinearSVC(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
import joblib

joblib.dump(model, "../models/genre_model.pkl")
joblib.dump(tfidf, "../models/tfidf.pkl")

print("Model Saved Successfully!")
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(xticks_rotation=90)

plt.show()
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(xticks_rotation=90)

plt.title("Confusion Matrix")
plt.show()
import matplotlib.pyplot as plt

models = ["Logistic Regression", "Linear SVM", "Naive Bayes"]
accuracy = [58.96, 59.47, 47.63]

plt.figure(figsize=(6,4))
plt.bar(models, accuracy)
plt.ylabel("Accuracy (%)")
plt.title("Algorithm Comparison")
plt.show()