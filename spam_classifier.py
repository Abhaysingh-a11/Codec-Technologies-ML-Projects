import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Sample Dataset (Replace with pd.read_csv("spam.csv") for larger Kaggle/UCI datasets)
data = {
    "label": [
        "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham",
        "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham"
    ],
    "message": [
        "Congratulations! You've won a $1,000 Walmart gift card. Click here to claim now!",
        "Hey, are we still meeting for lunch at 1 PM today?",
        "URGENT! Your bank account has been compromised. Verify your password immediately.",
        "Can you please send me the updated project slides before the 4 PM call?",
        "FREE entry into our weekly cash prize draw! Text WIN to 80085 now.",
        "Don't forget to pick up milk and eggs on your way home.",
        "Limited time offer! Buy 1 get 1 free on luxury watches. Order today!",
        "Happy birthday! Hope you have a wonderful day ahead.",
        "You have been pre-approved for a $50,000 personal loan with 0% interest.",
        "Let me know once you reach the airport safely.",
        "WINNER!! As a valued customer you have been selected to receive a £900 prize reward.",
        "I'll be working from home tomorrow, ping me on Slack if you need anything.",
        "Claim your free iPhone 16 Pro now! Offer expires in 10 minutes.",
        "Thanks for helping me debug that Python script earlier.",
        "Earn $500 a day working from home! No experience required. Sign up here.",
        "What time does the movie start tonight?",
        "Hot singles in your area are waiting to chat. Click the link now!",
        "Please find attached the quarterly sales report for your review.",
        "Final Notice: Your car warranty is about to expire. Call now to renew.",
        "See you at the gym at 6 AM!"
    ]
}

df = pd.DataFrame(data)
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# 2. Split Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label_num"], test_size=0.25, random_state=42, stratify=df["label_num"]
)

# 3. Convert Text to Numerical Features using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Train Multinomial Naive Bayes Model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 5. Evaluate the Model
y_pred = model.predict(X_test_tfidf)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

# 6. Prediction Function for New Emails
def predict_email(text: str) -> str:
    text_tfidf = vectorizer.transform([text])
    prediction = model.predict(text_tfidf)[0]
    probability = model.predict_proba(text_tfidf)[0][prediction]
    label = "SPAM" if prediction == 1 else "NOT SPAM (Ham)"
    return f"Prediction: {label} (Confidence: {probability * 100:.2f}%)"

# 7. Test with Custom Inputs
if __name__ == "__main__":
    print("-" * 50)
    samples = [
        "Claim your free $500 Amazon voucher by clicking this link!",
        "Hi team, the standup meeting has been moved to 11 AM."
    ]
    for sample in samples:
        print(f"Message: {sample}")
        print(predict_email(sample), "\n")
