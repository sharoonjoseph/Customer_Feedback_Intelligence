# Customer Feedback Intelligence System
## Technical Report

### 1. Introduction
This project develops a Machine Learning application that analyzes customer
reviews, predicts sentiment, and categorizes business feedback.

### 2. Problem Statement
E-commerce businesses receive large volumes of unstructured customer reviews.
Manual analysis is time-consuming. This system automates sentiment detection
and feedback categorization.

### 3. Dataset
Dataset: Women's Clothing E-Commerce Reviews
Original records: 23486
Records after cleaning: 22640
Training records: 18112
Testing records: 4528

### 4. Data Cleaning
Rows with missing review text or invalid/missing ratings were removed.
Exact duplicate rows were removed. Optional title and product category fields
were filled with suitable placeholders.

### 5. Sentiment Labeling
Rating 1–2: Negative; rating 3: Neutral; rating 4–5: Positive.
These are rating-derived labels, not independently human-annotated labels.

### 6. Exploratory Data Analysis
EDA includes sentiment distribution, rating distribution, review length,
frequent words, negative-review terms, and class imbalance.

### 7. Text Preprocessing
Lowercase normalization, HTML and URL removal, tokenization, stop-word removal,
and lemmatization. Negation words are preserved.

### 8. Feature Engineering
TF-IDF vectorization with unigrams and bigrams. The vectorizer is fitted only
on the training partition to prevent test-data leakage.

### 9. Machine Learning
Models compared: Multinomial Naive Bayes and Logistic Regression.
Train-test split: 80:20, stratified, random state 42.
Selected model based on weighted F1-score: Logistic Regression

### 10. Evaluation Results
Accuracy: 0.7845
Weighted Precision: 0.8257
Weighted Recall: 0.7845
Weighted F1-score: 0.8012

Refer to model_comparison.csv, evaluation_results.csv and confusion matrix
images for detailed results.

### 11. Feedback Categorization
Six categories: Product Quality, Delivery and Logistics, Pricing, Customer
Service, Returns and Refunds, and Other. A keyword-based rule system is used.

### 12. Application
A Streamlit dashboard supports individual review analysis, bulk CSV processing,
sentiment prediction, feedback categorization, confidence scores, and result
downloads.

### 13. Error Analysis
Five incorrect predictions are exported to five_incorrect_predictions.csv.
Discuss each example, considering mixed sentiment, ambiguous language,
rating-derived labels, short reviews, and model vocabulary/context limitations.

### 14. Limitations
Rating-derived labels may contain noise. Keyword-based categories may miss
context, implicit complaints, and reviews discussing multiple topics. The
dataset is specific to women's clothing reviews and may not generalize to
other industries.

### 15. Conclusion
The project demonstrates an end-to-end NLP and Machine Learning workflow for
customer feedback analysis, model comparison, business categorization, and
interactive application development.
