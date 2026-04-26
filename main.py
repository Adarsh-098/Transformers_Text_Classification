import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import pipeline

# Load dataset
data = pd.read_csv("IMDB Dataset.csv")

print(data.head())

# Convert sentiment labels
data['sentiment'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['review'],
    data['sentiment'],
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Load pre-trained sentiment pipeline
classifier = pipeline("sentiment-analysis")

# Test sample
sample_text = X_test.iloc[0]

result = classifier(sample_text[:500])

print("\nSample Review:")
print(sample_text[:500])

print("\nPrediction:")
print(result)