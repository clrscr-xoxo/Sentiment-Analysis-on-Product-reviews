import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- Step 1: Load and Prepare the Data ---
# Make sure 'flipkart_reviews_dataset.csv' is in the same directory
df = pd.read_csv('flipkart_reviews_dataset.csv')

# Remove rows with missing reviews
df.dropna(subset=['review'], inplace=True)

# Define a function to label sentiment based on star rating
def label_sentiment(rating):
    if rating <= 2:
        return 'Negative'
    elif rating == 3:
        return 'Neutral'
    else:  # Ratings 4 or 5
        return 'Positive'

# Apply the sentiment labeling function
df['sentiment'] = df['rating'].apply(label_sentiment)

# Define a function to clean the review text
def clean_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Keep only letters and spaces
    return text

# Apply the cleaning function
df['cleaned_review'] = df['review'].apply(clean_text)


# --- Step 2: Split the Data ---
X = df['cleaned_review']
y = df['sentiment']

# Split data into 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Data successfully loaded, cleaned, and split.")
print("-" * 30)


# --- Step 3: Vectorize with TF-IDF and Bigrams ---
# Using n-grams to consider both single words and two-word phrases
print("Initializing TF-IDF Vectorizer with bigrams...")
tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit and transform the training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
# Only transform the test data
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print("Text data vectorized.")
print("-" * 30)


# --- Step 4: Train the LinearSVC Model ---
print("Training the LinearSVC model...")
model = LinearSVC(random_state=42)
model.fit(X_train_tfidf, y_train)

print("Model training complete.")
print("-" * 30)


# --- Step 5: Evaluate the Model ---
print("Evaluating the model on the test set...")
y_pred = model.predict(X_test_tfidf)

# Calculate and print the model's accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Print the detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --- Step 6: Save the Model and Vectorizer ---
print("\nSaving model and vectorizer to disk...")
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')

print("Files saved successfully as 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl'")