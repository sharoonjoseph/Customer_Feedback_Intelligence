# Customer Feedback Intelligence System

An NLP and Machine Learning application that analyzes e-commerce
customer reviews, predicts sentiment, and categorizes feedback into
business-related categories. The project uses **Google Colab** for data
preparation and model training, and **Mac Terminal** to run the
Streamlit application locally. GitHub or cloud deployment is not
required for this workflow.

------------------------------------------------------------------------

## 1. Project Overview

E-commerce businesses receive large volumes of unstructured customer
reviews. These reviews contain information about product quality,
delivery experiences, pricing, customer service, and returns. Manually
reading and organizing every review can be time-consuming.

The **Customer Feedback Intelligence System** automates parts of this
process. It processes review text, predicts whether a review is
positive, negative, or neutral, and assigns it to one of six business
feedback categories. The Streamlit interface supports individual review
analysis and bulk CSV analysis.

### Objectives

-   Clean and prepare a public customer-review dataset.
-   Derive positive, negative, and neutral sentiment labels from
    customer ratings.
-   Explore review patterns through charts and word-frequency analysis.
-   Convert text into numerical features using TF-IDF.
-   Train and compare two machine-learning classifiers.
-   Evaluate the models using standard classification metrics.
-   Categorize reviews into six business categories using keyword-based
    rules.
-   Provide an interactive application for individual and bulk review
    analysis.

### Dataset

**Dataset:** Women's Clothing E-Commerce Reviews

The dataset contains customer review text and related information such
as ratings, review titles, and product department/class details.

The notebook expects a CSV containing at least: - `Review Text` ---
written customer feedback. - `Rating` --- customer rating on a 1--5
scale.

Other available columns are retained for analysis.

### Sentiment-labeling assumption

  Rating   Derived sentiment
  -------- -------------------
  1 or 2   Negative
  3        Neutral
  4 or 5   Positive

These are **rating-derived labels**, not independently human-annotated
labels. A rating may not always represent the exact sentiment expressed
in the text. This assumption must be considered when interpreting model
performance.

------------------------------------------------------------------------

## 2. Technologies Used

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Google Colab                        Data preparation, model training,
                                      evaluation, and artifact generation

  Mac Terminal                        Local environment setup and
                                      application execution

  Pandas                              Dataset loading, cleaning, and
                                      manipulation

  NumPy                               Numerical operations

  NLTK                                Stop-word handling and
                                      lemmatization

  Scikit-learn                        TF-IDF, model training, splitting,
                                      and evaluation

  Matplotlib                          Data visualization

  Seaborn                             Statistical charts and confusion
                                      matrices

  WordCloud                           Frequent-word visualization

  Joblib                              Saving and loading trained model
                                      objects

  Streamlit                           Interactive local web application
  -----------------------------------------------------------------------

### Machine-learning models

The notebook trains and compares:

1.  **Multinomial Naive Bayes** --- a probabilistic classifier commonly
    used with non-negative text features.
2.  **Logistic Regression** --- a linear classification algorithm that
    estimates class probabilities from input features.

The final model is selected using the **weighted F1-score** on the
held-out test set. Actual scores are generated when the notebook is
executed; this README does not assume performance values.

### Text feature extraction

The project uses **TF-IDF (Term Frequency--Inverse Document Frequency)**
to represent review text numerically. The vectorizer uses unigrams and
bigrams, subject to configured vocabulary and frequency limits.

------------------------------------------------------------------------

## 3. Project Workflow

### Stage 1 --- Dataset loading and inspection

The CSV is uploaded in Google Colab and loaded with Pandas. The notebook
inspects dataset dimensions, columns, data types, missing values,
duplicates, rating distribution, and descriptive statistics.

### Stage 2 --- Data cleaning

The cleaning process: - Removes an exported index column such as
`Unnamed: 0`, if present. - Removes rows without review text or a valid
rating. - Trims leading and trailing whitespace from review text. -
Keeps ratings in the expected range of 1 to 5. - Removes exact duplicate
rows. - Fills missing optional title and product-category fields with
placeholders.

The cleaned dataset is saved as `data/cleaned_reviews.csv`.

### Stage 3 --- Sentiment labeling

Each retained review receives a label from its rating: 1--2 Negative, 3
Neutral, and 4--5 Positive. The notebook displays the count and
percentage of records in each class.

### Stage 4 --- Exploratory Data Analysis

The notebook explores: - Sentiment-class distribution. - Rating
distribution. - Review length, measured in words. - Frequent words
across reviews. - A word cloud. - Common words in negative reviews. -
Class imbalance.

Charts are saved in `outputs/`.

### Stage 5 --- Text preprocessing

Review text is prepared through: 1. Lowercase normalization. 2. HTML-tag
removal. 3. URL removal. 4. Removal of non-alphabetic characters. 5.
Tokenization by splitting text into tokens. 6. Stop-word removal. 7.
Lemmatization.

Negation terms such as `not`, `no`, `nor`, and `never` are retained
because they can change a review's meaning.

### Stage 6 --- Train-test split and TF-IDF

The data is split into training and testing partitions using an 80:20
ratio, stratified by sentiment class, with a fixed random seed. The
TF-IDF vectorizer is fitted **only on training text** and then used to
transform test text. This prevents the test partition from influencing
the learned vocabulary and inverse-document-frequency values.

### Stage 7 --- Model training and comparison

Multinomial Naive Bayes and Logistic Regression are trained using the
same TF-IDF training features. They are compared using accuracy,
weighted precision, weighted recall, and weighted F1-score. The model
with the highest weighted F1-score is selected for the application.
Results are saved in `outputs/model_comparison.csv`.

### Stage 8 --- Model evaluation and error analysis

The selected model is evaluated on the held-out test set. The notebook
generates a classification report, confusion matrices, and a CSV
containing up to five incorrect predictions. These examples should be
inspected and discussed in the technical report. Possible causes include
mixed opinions, ambiguous wording, short reviews, rating-derived label
noise, and vocabulary limitations.

### Stage 9 --- Feedback categorization

Reviews are assigned to six business categories using keyword-based
rules:

1.  **Product Quality**
2.  **Delivery and Logistics**
3.  **Pricing**
4.  **Customer Service**
5.  **Returns and Refunds**
6.  **Other**

The current implementation checks categories in the order defined in the
keyword dictionary and assigns the first category with a matching
keyword. If no category matches, the review is assigned to `Other`.

This is a rule-based categorization method, not a separately trained
category-classification model. A review mentioning more than one topic
receives only one category in this implementation.

### Stage 10 --- Streamlit application

The Streamlit application has four navigation sections:

-   **Dashboard:** introduces the system and its capabilities.
-   **Individual Review Analysis:** accepts one review and displays
    predicted sentiment, feedback category, and the model's maximum
    predicted class probability.
-   **Bulk CSV Analysis:** accepts a CSV file, lets the user select the
    review-text column when necessary, predicts each review, displays
    summary charts, and provides a downloadable results CSV.
-   **About:** describes the project, models, and categories.

The confidence value is the classifier's maximum predicted class
probability. It is a model score, not a guarantee that the prediction is
correct.

------------------------------------------------------------------------

## 4. Project Folder Structure

The project is prepared in Google Colab and downloaded as a ZIP file.
After extracting it on the Mac, the application folder should look like
this:

``` text
Customer_Feedback_Intelligence/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_info.json
│
├── data/
│   ├── cleaned_reviews.csv
│   └── final_categorized_reviews.csv
│
└── outputs/
    ├── Technical_Report.md
    ├── project_summary.json
    ├── model_comparison.csv
    ├── evaluation_results.csv
    ├── five_incorrect_predictions.csv
    ├── sentiment_distribution.png
    ├── rating_distribution.png
    ├── review_length_distribution.png
    ├── wordcloud.png
    ├── negative_review_words.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── category_sentiment.png
    └── negative_feedback_categories.png
```

The Colab notebook (`Customer_Feedback_Intelligence_Assignment_2.ipynb`)
is retained separately as a project deliverable.

The trained model files and TF-IDF vectorizer are required by `app.py`.
Keep the complete `models/` directory alongside the application file. Do
not move or rename the model files unless the paths in `app.py` are
updated accordingly.

------------------------------------------------------------------------

## 5. Installation Instructions on macOS

### Requirements

-   macOS with Python 3.9 or later recommended.
-   Apple Silicon Macs (M1/M2/M3/M4) are supported through Python
    packages that provide compatible builds.
-   Internet access to install dependencies.
-   The project ZIP generated by the Colab notebook.

### Step 1 --- Download and extract the project

Download `Customer_Feedback_Submission.zip` from the final download cell
in Google Colab. By default, the browser saves it to the Mac's Downloads
folder.

Open Terminal and run:

``` bash
cd ~/Downloads
unzip Customer_Feedback_Submission.zip
cd Customer_Feedback_Intelligence
```

If the ZIP or extracted folder is stored in another location, adjust the
commands to use that location.

### Step 2 --- Create a virtual environment

``` bash
python3 -m venv venv
```

A virtual environment keeps this project's Python packages separate from
other projects on the computer.

### Step 3 --- Activate the virtual environment

``` bash
source venv/bin/activate
```

### Step 4 --- Install dependencies

``` bash
pip install -r requirements.txt
```

This installs the Python libraries required by the Streamlit
application.

### Step 5 --- Verify required files

Confirm that these paths exist:

``` text
app.py
requirements.txt
models/sentiment_model.pkl
models/tfidf_vectorizer.pkl
models/model_info.json
```

The application cannot load its classifier or vectorizer if the model
files are missing.

------------------------------------------------------------------------

## 6. How to Execute the Application

With the virtual environment activated and Terminal positioned in the
project directory, run:

``` bash
streamlit run app.py
```

Streamlit starts a local development server. Open the local URL shown in
Terminal, usually:

``` text
http://localhost:8501
```

The application runs on the Mac itself. **GitHub, Streamlit Community
Cloud, Snowflake, and cloud deployment are not required** for this local
execution workflow.

### Individual Review Analysis

1.  Select **Individual Review Analysis** from the sidebar.
2.  Enter a customer review.
3.  Click **Analyze Review**.
4.  Inspect the predicted sentiment, feedback category, and confidence
    score.

Example input:

``` text
The fabric quality is excellent and the dress is very comfortable.
```

### Bulk CSV Analysis

1.  Select **Bulk CSV Analysis**.
2.  Upload a CSV containing customer reviews.
3.  Select the review-text column if it is not detected automatically.
4.  Click **Analyze All Reviews**.
5.  Inspect predictions and sentiment/category summaries.
6.  Click **Download Analysis Results** to save the results as a CSV.

The application recognizes common column names such as `Review Text`,
`Review`, or `Text`; otherwise, the user can select the appropriate
column.

### Stop the application

Return to the Terminal window running Streamlit and press:

``` text
Ctrl + C
```

To run it again, open Terminal, enter the project directory, activate
the virtual environment, and execute `streamlit run app.py`.

------------------------------------------------------------------------

## 7. Google Colab Workflow

The notebook is used for model development and artifact generation. Open
`Customer_Feedback_Intelligence_Assignment_2.ipynb` in Google Colab and
execute its cells in order.

The notebook: 1. Installs and imports the required libraries. 2. Uploads
and inspects the customer-review CSV. 3. Cleans the dataset and creates
rating-derived sentiment labels. 4. Performs EDA and saves charts. 5.
Preprocesses the review text. 6. Splits the data and extracts TF-IDF
features. 7. Trains and compares Naive Bayes and Logistic Regression. 8.
Evaluates the selected model and exports error examples. 9. Categorizes
feedback into six business categories. 10. Saves the model, vectorizer,
Streamlit application, README, report, and other outputs. 11. Packages
the application files into `Customer_Feedback_Submission.zip` for
download.

After the ZIP has been downloaded and extracted on the Mac, use the
Terminal instructions above to run the Streamlit application locally.

------------------------------------------------------------------------

## 8. Outputs and Evaluation Files

  --------------------------------------------------------------------------------
  File                                         Description
  -------------------------------------------- -----------------------------------
  `model_comparison.csv`                       Accuracy, weighted precision,
                                               recall, and F1-score for both
                                               models

  `evaluation_results.csv`                     Detailed classification report for
                                               the selected model

  `five_incorrect_predictions.csv`             Up to five incorrectly classified
                                               test reviews

  `confusion_matrix.png`                       Confusion matrix for the selected
                                               model

  `confusion_matrix_naive_bayes.png`           Naive Bayes confusion matrix

  `confusion_matrix_logistic_regression.png`   Logistic Regression confusion
                                               matrix

  `sentiment_distribution.png`                 Distribution of sentiment labels

  `rating_distribution.png`                    Distribution of customer ratings

  `review_length_distribution.png`             Review-length distribution

  `wordcloud.png`                              Frequently occurring review terms

  `negative_review_words.png`                  Frequent terms in negative reviews

  `category_sentiment.png`                     Sentiment counts across feedback
                                               categories

  `negative_feedback_categories.png`           Negative review counts by category

  `project_summary.json`                       Dataset, model, and evaluation
                                               summary
  --------------------------------------------------------------------------------

Use the actual values produced by your notebook run in the final report.
Do not insert estimated or assumed performance values.

------------------------------------------------------------------------

## 9. Limitations

-   **Rating-derived labels:** A numerical rating does not always match
    the sentiment expressed in the review text. Training labels may
    contain noise.
-   **Domain specificity:** The model is trained on women's clothing
    reviews. Its performance on unrelated industries has not been
    established.
-   **Rule-based categorization:** Keyword rules may fail to understand
    context, synonyms, implicit complaints, spelling variations, or
    multiple topics in one review.
-   **Single-category assignment:** The current category function
    assigns the first matching category rather than multiple categories.
-   **Predicted probability:** The displayed confidence is the
    classifier's maximum predicted class probability and is not
    necessarily a calibrated measure of correctness.
-   **Evaluation scope:** Test metrics measure performance against
    rating-derived labels in the held-out portion of this dataset. They
    do not establish performance against independently human-annotated
    sentiment.
-   **Local execution:** The application runs locally and does not
    require a paid API or cloud deployment.

### Possible future improvements

-   Create a manually reviewed sentiment test set.
-   Improve category classification using labeled data and a supervised
    classifier.
-   Support multi-label categorization for reviews discussing multiple
    business issues.
-   Improve handling of negation, spelling variations, and context.
-   Evaluate probability calibration and monitor performance on new
    reviews.

------------------------------------------------------------------------

## 10. AI Assistance and External References

AI-assisted development tools were used to support parts of the project,
including code organization, implementation guidance, and documentation
preparation. The implementation, generated outputs, and final submission
should be reviewed and understood by the project author.

External libraries and tools include Python, Pandas, NumPy, NLTK,
Scikit-learn, Matplotlib, Seaborn, WordCloud, Joblib, and Streamlit.
Cite the original public dataset page or download source used for this
project.

Disclose reused code, datasets, external references, and AI assistance
in accordance with the assignment instructions.


