import joblib

# Load model and TF-IDF
model = joblib.load("../models/genre_model.pkl")
tfidf = joblib.load("../models/tfidf.pkl")

print("========== Movie Genre Prediction ==========")

while True:
    plot = input("\nEnter Movie Plot: ")

    if plot.strip() == "":
        print("Please enter a valid movie plot.")
        continue

    plot_vector = tfidf.transform([plot])
    prediction = model.predict(plot_vector)

    print("Predicted Genre:", prediction[0])

    choice = input("\nPredict another movie? (y/n): ").lower()
    if choice != "y":
        print("Thank you!")
        break