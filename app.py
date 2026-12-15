import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        if resource == "stopwords":
            stopwords.words("english")
        elif resource == "wordnet":
            WordNetLemmatizer().lemmatize("reviews")
        else:
            nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download(resource, quiet=True)

st.set_page_config(
    page_title="Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_models():
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    model = joblib.load("models/sentiment_model.pkl")
    return vectorizer, model

try:
    vectorizer, model = load_models()
except Exception as e:
    st.error("Unable to load ML models. Check that the models folder is present.")
    st.exception(e)
    st.stop()

stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(tokens)

category_keywords = {
    "Product Quality": [
        "quality", "fabric", "material", "stitch", "seam",
        "color", "colour", "size", "fit", "comfortable",
        "uncomfortable", "defect", "damaged", "poorly made",
        "shrink", "shrinkage", "thin", "thick", "design", "durable"
    ],
    "Delivery and Logistics": [
        "delivery", "shipping", "shipped", "delivered", "package",
        "packaging", "shipment", "courier", "tracking", "arrived", "arrival"
    ],
    "Pricing": [
        "price", "expensive", "cheap", "cost", "discount",
        "sale", "overpriced", "value", "worth", "affordable", "money"
    ],
    "Customer Service": [
        "customer service", "support", "staff", "representative",
        "assistance", "response", "help desk", "service"
    ],
    "Returns and Refunds": [
        "return", "refund", "exchange", "reimbursement",
        "replacement", "store credit", "money back"
    ]
}

def categorize_feedback(review):
    text = str(review).lower()
    for category, keywords in category_keywords.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                return category
    return "Other"

def predict_review(review):
    processed = preprocess_text(review)
    features = vectorizer.transform([processed])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return {
        "Sentiment": prediction,
        "Category": categorize_feedback(review),
        "Confidence": float(np.max(probabilities))
    }

st.title("📊 Customer Feedback Intelligence System")
st.write(
    "An ML-powered application that analyzes customer reviews, "
    "identifies sentiment and categorizes business feedback."
)
st.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Individual Review Analysis", "Bulk CSV Analysis", "About"]
)

if page == "Dashboard":
    st.header("Customer Feedback Dashboard")
    st.write("Analyze customer feedback using machine learning and NLP.")
    c1, c2, c3 = st.columns(3)
    c1.metric("ML Model", "Ready")
    c2.metric("Sentiment Classes", "3")
    c3.metric("Business Categories", "6")
    st.subheader("System Capabilities")
    st.markdown("""
    - Positive, Negative and Neutral sentiment prediction
    - Product Quality, Delivery and Logistics, Pricing
    - Customer Service, Returns and Refunds, Other
    - Individual review analysis and bulk CSV processing
    """)

elif page == "Individual Review Analysis":
    st.header("Individual Customer Review Analysis")
    review = st.text_area(
        "Enter customer review",
        placeholder="Example: The product quality is excellent..."
    )
    if st.button("Analyze Review", type="primary"):
        if review.strip():
            result = predict_review(review)
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", result["Sentiment"])
            c2.metric("Feedback Category", result["Category"])
            c3.metric("Confidence", f'{result["Confidence"] * 100:.2f}%')
            st.subheader("Prediction Confidence")
            st.progress(result["Confidence"])
        else:
            st.warning("Please enter a review.")

elif page == "Bulk CSV Analysis":
    st.header("Bulk Customer Review Analysis")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Dataset")
        st.write("Records:", len(data))
        st.dataframe(data.head(), use_container_width=True)

        possible_columns = [
            col for col in data.columns
            if col.strip().lower() in ["review text", "review", "text"]
        ]
        if possible_columns:
            review_column = possible_columns[0]
        else:
            review_column = st.selectbox(
                "Select the customer review column", data.columns
            )

        if st.button("Analyze All Reviews", type="primary"):
            if len(data) == 0:
                st.warning("The uploaded CSV contains no records.")
            else:
                results = []
                progress = st.progress(0)
                reviews = data[review_column].fillna("").astype(str).tolist()

                for i, review in enumerate(reviews):
                    if review.strip():
                        results.append(predict_review(review))
                    else:
                        results.append({
                            "Sentiment": "Invalid",
                            "Category": "Other",
                            "Confidence": 0.0
                        })
                    progress.progress((i + 1) / len(reviews))

                result_df = data.copy()
                result_df["Predicted Sentiment"] = [
                    item["Sentiment"] for item in results
                ]
                result_df["Feedback Category"] = [
                    item["Category"] for item in results
                ]
                result_df["Confidence"] = [
                    round(item["Confidence"] * 100, 2) for item in results
                ]

                st.success("Analysis completed!")
                st.subheader("Prediction Results")
                st.dataframe(result_df, use_container_width=True)

                valid_results = result_df[
                    result_df["Predicted Sentiment"] != "Invalid"
                ]
                sentiment_counts = valid_results[
                    "Predicted Sentiment"
                ].value_counts()

                st.subheader("Sentiment Summary")
                c1, c2, c3 = st.columns(3)
                for col, sentiment in zip(
                    [c1, c2, c3], ["Positive", "Negative", "Neutral"]
                ):
                    col.metric(sentiment, int(sentiment_counts.get(sentiment, 0)))

                st.subheader("Sentiment Distribution")
                st.bar_chart(sentiment_counts)

                st.subheader("Negative Feedback by Category")
                negative_data = valid_results[
                    valid_results["Predicted Sentiment"] == "Negative"
                ]
                st.bar_chart(negative_data["Feedback Category"].value_counts())

                csv_data = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Analysis Results",
                    data=csv_data,
                    file_name="customer_feedback_results.csv",
                    mime="text/csv"
                )

elif page == "About":
    st.header("About the Project")
    st.write("""
    Customer Feedback Intelligence System is an NLP and Machine Learning
    application for customer review sentiment analysis and business feedback
    categorization.

    **Classifiers:** Multinomial Naive Bayes and Logistic Regression.

    **Feature extraction:** TF-IDF.

    **Sentiment classes:** Positive, Negative and Neutral.

    **Business categories:** Product Quality, Delivery and Logistics, Pricing,
    Customer Service, Returns and Refunds, and Other.
    """)
    st.caption(
        "Sentiment labels are rating-derived. Feedback categories use "
        "keyword-based rules and may not capture every contextual meaning."
    )
