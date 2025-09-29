import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# -----------------------------
# Step 1: Load dataset
# -----------------------------
# Save your sample dataset as 'spam.csv' in the same folder
df = pd.read_csv("spam.csv", encoding="latin-1")[['v1','v2']]
df.columns = ['label','message']
df['label'] = df['label'].map({'ham':0, 'spam':1})

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("Label distribution:\n", df['label'].value_counts())

# -----------------------------
# Step 2: Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

# -----------------------------
# Step 3: TF-IDF vectorization
# -----------------------------
tfidf = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# -----------------------------
# Step 4: Train Naive Bayes classifier
# -----------------------------
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("\n🎯 SMS Spam Detection Model Ready!")

# -----------------------------
# Step 5: User input for prediction
# -----------------------------
while True:
    user_input = input("\nEnter SMS message (or type 'exit' to quit):\n")
    if user_input.lower() == "exit":
        break
    msg_tfidf = tfidf.transform([user_input])
    pred = model.predict(msg_tfidf)[0]
    label = "Spam" if pred==1 else "Legitimate"
    print(f"✅ Predicted: {label}")
