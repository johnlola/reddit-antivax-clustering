# train_model.py - Simple, Error-Free Script to Train and Save Model
# Run: python train_model.py
# Assumes reddit_vm.csv in same folder. Install: pip install -r requirements.txt

import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import joblib
# Use iterative_train_test_split for multi-label stratification
try:
    from skmultilearn.model_selection import iterative_train_test_split
except ImportError:
    print("Error: The 'scikit-multilearn' package is not installed.")
    print("Please install it by running: pip install scikit-multilearn")
    exit()

# Download NLTK data (safe, quiet)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("Loading dataset...")
df = pd.read_csv('reddit_vm.csv')

# Basic prep: Merge body/title, drop NaN
df['text'] = df['body'].fillna(df['title'].fillna(''))
df = df.dropna(subset=['text'])
df['text'] = df['text'].astype(str)

# Clean text function (simple, no spacy)
def clean_text(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)  # Remove URLs
    text = re.sub(r'\s+', ' ', text)  # Normalize spaces
    text = text.lower().strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 2]
    return ' '.join(tokens)

df['clean_text'] = df['text'].apply(clean_text)

print(f"Dataset shape: {df.shape}")

# Simple EDA: Word Cloud
def make_wordcloud(texts, filename='wordcloud.png'):
    all_text = ' '.join(texts)
    if len(all_text) > 0:
        wc = WordCloud(width=800, height=400, background_color='white').generate(all_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title('Vaccine Hesitancy Word Cloud')
        plt.savefig(filename)
        plt.close()
    print(f"Word cloud saved: {filename}")

make_wordcloud(df['clean_text'])

# Simple sentiment proxy (word count for negativity, no VADER)
def simple_neg_score(text):
    neg_words = ['danger', 'risk', 'scare', 'bad', 'harm', 'death']
    words = text.split()
    neg_count = sum(1 for w in words if w in neg_words)
    return neg_count / len(words) if words else 0

df['neg_score'] = df['clean_text'].apply(simple_neg_score)

# Plot sentiment over time (use 'created' as timestamp proxy)
df['year'] = pd.to_datetime(df['created'], unit='s').dt.year
plt.figure(figsize=(10, 5))
plt.scatter(df['year'], df['neg_score'], alpha=0.5)
plt.title('Negativity Over Time')
plt.xlabel('Year')
plt.ylabel('Negative Word Ratio')
plt.savefig('neg_time.png')
plt.close()
print("Negativity plot saved: neg_time.png")

# Aspects and labeling (simple binary negative hesitancy)
aspects = ['safety', 'efficacy', 'autism_risk', 'ethics']
num_aspects = len(aspects)

def label_aspects(text):
    labels = [0] * num_aspects  # List of int
    text_lower = text.lower()
    # Safety neg (ingredients fears)
    if any(word in text_lower for word in ['mercury', 'thimerosal', 'toxin', 'poison']):
        labels[0] = 1
    # Efficacy neg
    if any(word in text_lower for word in ['failure', 'ineffective', 'doesnt work', 'weak']):
        labels[1] = 1
    # Autism risk
    if 'autism' in text_lower or 'asd' in text_lower:
        labels[2] = 1
    # Ethics/access
    if any(word in text_lower for word in ['neglect', 'access', 'poor', 'unfair']):
        labels[3] = 1
    return labels

df['labels'] = df['clean_text'].apply(label_aspects)

# y as np array (fixed dtype)
y = np.array(df['labels'].tolist(), dtype=int)

# Correctly calculate and print label distribution
label_counts = y.sum(axis=0)
print(f"Label distribution:\n{dict(zip(aspects, label_counts))}")

# Data split
X = df['clean_text']
# Use iterative split for multi-label stratification to ensure all labels are in both sets
X_np = X.to_numpy().reshape(-1, 1)
X_train_np, y_train, X_test_np, y_test = iterative_train_test_split(X_np, y, test_size = 0.2)
X_train, X_test = pd.Series(X_train_np.ravel(), name='clean_text'), pd.Series(X_test_np.ravel(), name='clean_text')

# Simple augmentation (10% swap for 'regional' dialect)
X_train_list = X_train.tolist()
n_aug = int(0.1 * len(X_train_list))
aug_idx = np.random.choice(len(X_train_list), n_aug, replace=False)
for i in aug_idx:
    if 'realize' in X_train_list[i]:
        X_train_list[i] = X_train_list[i].replace('realize', 'realise')  # UK spelling proxy
X_train = pd.Series(X_train_list, index=X_train.index)

# TF-IDF (simple)
tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train model
print("Training model...")
clf = MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=200))
clf.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = clf.predict(X_test_tfidf)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=aspects))
macro_f1 = f1_score(y_test, y_pred, average='macro')
print(f"Macro F1 Score: {macro_f1:.3f}")

# Save
joblib.dump({'clf': clf, 'tfidf': tfidf, 'aspects': aspects}, 'hesitancy_model.pkl')
print("Model saved: hesitancy_model.pkl")

# Simple counterfactual example
sample_text = X_test.iloc[0]
orig_pred_proba_list = clf.predict_proba(tfidf.transform([sample_text]))
orig_pred = orig_pred_proba_list[2][0, 1]  # Prob of '1' for the 3rd aspect (autism_risk)
cf_text = re.sub(r'\bautism\b', '', str(sample_text))  # Remove trigger, ensure string type
cf_pred_proba_list = clf.predict_proba(tfidf.transform([cf_text]))
cf_pred = cf_pred_proba_list[2][0, 1]  # Prob of '1' for the 3rd aspect (autism_risk)
print(f"\nExample CF: Original autism_risk={orig_pred}, After removal={cf_pred}")