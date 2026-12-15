# Customer Feedback Intelligence System

An NLP and Machine Learning application that analyzes e-commerce customer reviews, predicts sentiment, and categorizes feedback into business-related categories.

The project uses **Google Colab** for dataset preparation, model training, evaluation, and artifact generation. The **Streamlit application** can be run locally on macOS and, optionally, deployed through **GitHub and Streamlit Community Cloud**.

---

## 1. Project Overview

E-commerce businesses receive large volumes of unstructured customer reviews. These reviews contain information about product quality, delivery experiences, pricing, customer service, and returns. Manually reading and organizing every review can be time-consuming.

The **Customer Feedback Intelligence System** automates parts of this process. It processes review text, predicts whether a review is positive, negative, or neutral, and assigns it to one of six business feedback categories. The Streamlit interface supports individual review analysis and bulk CSV analysis.

### Objectives

- Clean and prepare a public customer-review dataset.
- Derive positive, negative, and neutral sentiment labels from customer ratings.
- Explore review patterns through charts and word-frequency analysis.
- Convert text into numerical features using TF-IDF.
- Train and compare two machine-learning classifiers.
- Evaluate the models using standard classification metrics.
- Categorize reviews into six business categories using keyword-based rules.
- Provide an interactive application for individual and bulk review analysis.

### Dataset

**Dataset:** Women's Clothing E-Commerce Reviews

The dataset contains customer review text and related information such as ratings, review titles, and product department/class details.

The notebook expects a CSV containing at least:

| Column | Description |
|---|---|
| `Review Text` | Written customer feedback |
| `Rating` | Customer rating on a 1–5 scale |

Other available columns may be retained for analysis.

### Sentiment-labeling assumption

| Rating | Derived sentiment |
|---|---|
| 1 or 2 | Negative |
| 3 | Neutral |
| 4 or 5 | Positive |

These are **rating-derived labels**, not independently human-annotated labels. A rating may not always represent the exact sentiment expressed in the text. This assumption must be considered when interpreting model performance.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Data preparation, model training, evaluation, and artifact generation |
| macOS Terminal | Local environment setup and application execution |
| Pandas and NumPy | Dataset manipulation and numerical operations |
| NLTK | Stop-word handling and lemmatization |
| Scikit-learn | TF-IDF, model training, splitting, and evaluation |
| Matplotlib and Seaborn | Data visualization and confusion matrices |
| WordCloud | Frequent-word visualization |
| Joblib | Saving and loading trained model objects |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and remote source-code repository (optional deployment workflow) |
| Streamlit Community Cloud | Optional hosting for the Streamlit application |

### Machine-learning models

The notebook trains and compares:

1. **Multinomial Naive Bayes** — a probabilistic classifier commonly used with non-negative text features.
2. **Logistic Regression** — a linear classification algorithm that estimates class probabilities from input features.

The final model is selected using the **weighted F1-score** on the held-out test set. Actual scores are generated when the notebook is executed; use the values from the generated evaluation files in the final report.

### Text feature extraction

The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to represent review text numerically. The vectorizer uses unigrams and bigrams, subject to the configured vocabulary and frequency limits.

---

## 3. Project Workflow

### Stage 1 — Dataset loading and inspection

The CSV is uploaded in Google Colab and loaded with Pandas. The notebook inspects dataset dimensions, columns, data types, missing values, duplicates, rating distribution, and descriptive statistics.

### Stage 2 — Data cleaning

The cleaning process:

- Removes an exported index column such as `Unnamed: 0`, if present.
- Removes rows without review text or a valid rating.
- Trims leading and trailing whitespace from review text.
- Keeps ratings in the expected range of 1 to 5.
- Removes exact duplicate rows.
- Fills missing optional title and product-category fields with placeholders.

The cleaned dataset is saved as `data/cleaned_reviews.csv`.

### Stage 3 — Sentiment labeling

Each retained review receives a label from its rating: 1–2 Negative, 3 Neutral, and 4–5 Positive. The notebook displays the count and percentage of records in each class.

### Stage 4 — Exploratory Data Analysis

The notebook explores:

- Sentiment-class distribution.
- Rating distribution.
- Review length, measured in words.
- Frequent words across reviews and a word cloud.
- Common words in negative reviews.
- Class imbalance.
- Sentiment distribution across feedback categories.

Charts are saved in `outputs/`.

### Stage 5 — Text preprocessing

Review text is prepared through:

1. Lowercase normalization.
2. HTML-tag removal.
3. URL removal.
4. Removal of non-alphabetic characters.
5. Tokenization.
6. Stop-word removal.
7. Lemmatization.

Negation terms such as `not`, `no`, `nor`, and `never` are retained because they can change a review's meaning.

### Stage 6 — Train-test split and TF-IDF

The data is split into training and testing partitions using an 80:20 ratio, stratified by sentiment class, with a fixed random seed. The TF-IDF vectorizer is fitted **only on training text** and then used to transform test text. This prevents the test partition from influencing the learned vocabulary and inverse-document-frequency values.

### Stage 7 — Model training and comparison

Multinomial Naive Bayes and Logistic Regression are trained using the same TF-IDF training features. They are compared using accuracy, weighted precision, weighted recall, and weighted F1-score. The model with the highest weighted F1-score is selected for the application. Results are saved in `outputs/model_comparison.csv`.

### Stage 8 — Model evaluation and error analysis

The selected model is evaluated on the held-out test set. The notebook generates a classification report, confusion matrices, and a CSV containing up to five incorrect predictions. These examples should be inspected and discussed in the technical report. Possible causes include mixed opinions, ambiguous wording, short reviews, rating-derived label noise, and vocabulary limitations.

### Stage 9 — Feedback categorization

Reviews are assigned to six business categories using keyword-based rules:

1. **Product Quality**
2. **Delivery and Logistics**
3. **Pricing**
4. **Customer Service**
5. **Returns and Refunds**
6. **Other**

The current implementation checks categories in the order defined in the keyword dictionary and assigns the first category with a matching keyword. If no category matches, the review is assigned to `Other`.

This is a rule-based categorization method, not a separately trained category-classification model. A review mentioning more than one topic receives only one category in this implementation.

### Stage 10 — Streamlit application

The Streamlit application has four navigation sections:

- **Dashboard:** introduces the system and its capabilities.
- **Individual Review Analysis:** accepts one review and displays predicted sentiment, feedback category, and the model's maximum predicted class probability.
- **Bulk CSV Analysis:** accepts a CSV file, lets the user select the review-text column when necessary, predicts each review, displays summary charts, and provides a downloadable results CSV.
- **About:** describes the project, models, and categories.

The confidence value is the classifier's maximum predicted class probability. It is a model score, not a guarantee that the prediction is correct.

---

## 4. Project Folder Structure

After extracting the project ZIP or cloning the repository, the application folder should contain the following items. The exact generated output files may vary depending on the notebook run.

```text
Customer_Feedback_Intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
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

The Colab notebook (`Customer_Feedback_Intelligence_Assignment_2.ipynb`) is retained separately as a project deliverable.

**Important:** `app.py` must be able to find the trained model and TF-IDF vectorizer. Keep the complete `models/` directory alongside the application file. Do not move or rename model files unless the corresponding paths in `app.py` are updated.

---

## 5. Installation and Local Execution on macOS

### Requirements

- macOS (Apple Silicon M1/M2/M3/M4 supported).
- Python 3.9 or later, compatible with the installed project dependencies.
- Internet access to install dependencies.
- The extracted project folder or a local clone of the GitHub repository.

### Step 1 — Open Terminal and enter the project directory

If your project is stored in `Documents/Assignment2`, run:

```bash
cd ~/Documents/Assignment2/Customer_Feedback_Intelligence
```

If you stored it elsewhere, change the path accordingly.

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
```

A virtual environment keeps this project's Python packages separate from other projects on the computer.

### Step 3 — Activate the virtual environment

```bash
source venv/bin/activate
```

The Terminal prompt should now show `(venv)`.

### Step 4 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the Python libraries required by the Streamlit application.

### Step 5 — Verify required files

Confirm that these files exist:

```text
app.py
requirements.txt
models/sentiment_model.pkl
models/tfidf_vectorizer.pkl
models/model_info.json
```

The application cannot load its classifier or vectorizer if the required model files are missing. The filenames above should match the actual filenames generated by the notebook and referenced in `app.py`.

### Step 6 — Start the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in Terminal, usually:

```text
http://localhost:8501
```

Keep the Terminal window open while using the application. To stop the server, return to Terminal and press `Control + C`.

### Run the application again later

```bash
cd ~/Documents/Assignment2/Customer_Feedback_Intelligence
source venv/bin/activate
python -m streamlit run app.py
```

### If the virtual environment stops working after moving the project

Virtual environments can contain absolute paths. If the project folder is moved, the old environment may no longer work. Recreate it from the project directory:

```bash
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

This removes and recreates only the `venv/` directory; it does not delete the source code, data, or model files.

---

## 6. GitHub Repository Setup (Optional)

GitHub can be used to store the source code remotely, track changes, and connect the project to Streamlit Community Cloud. **GitHub is not required to run the application locally.**

### Step 1 — Create a GitHub repository

1. Sign in at [GitHub](https://github.com/).
2. Create a new repository named `Customer_Feedback_Intelligence`.
3. For the simplest Streamlit Community Cloud setup, make the repository public.
4. Do not initialize it with a README, `.gitignore`, or license if you are pushing this existing local project.
5. Copy the repository's HTTPS URL.

### Step 2 — Create a `.gitignore` file

From the project directory, run:

```bash
cat > .gitignore <<'EOF'
venv/
.venv/
__pycache__/
*.py[cod]
.DS_Store
.ipynb_checkpoints/
.env
EOF
```

This prevents the local virtual environment, cache files, operating-system metadata, and environment files from being added to Git.

Do not commit passwords, API keys, access tokens, or other private credentials. Check the size of datasets and model artifacts before pushing; large files may exceed GitHub's ordinary file-size limits.

### Step 3 — Initialize Git and configure your identity

```bash
git init
git branch -M main
git config --global user.name "Your GitHub Name"
git config --global user.email "YOUR_GITHUB_EMAIL"
```

Replace the placeholders with the name and email you want associated with your commits.

### Step 4 — Stage and review project files

```bash
git add .
git status
```

Review the output before committing. Confirm that `venv/`, `.env`, credentials, and unnecessary large files are not included.

### Step 5 — Commit the files

```bash
git commit -m "Initial upload of Customer Feedback Intelligence System"
```

### Step 6 — Connect the GitHub repository

Replace the example URL with the HTTPS URL copied from your GitHub repository:

```bash
git remote add origin https://github.com/YOUR_USERNAME/Customer_Feedback_Intelligence.git
```

Check the remote:

```bash
git remote -v
```

### Step 7 — Push the project to GitHub

```bash
git push -u origin main
```

If Git requests authentication, complete the browser sign-in or the authentication method presented by Git. A normal GitHub account password is not accepted as an HTTPS Git password.

### Updating GitHub after changing project files

After editing the application or documentation, run:

```bash
git add .
git commit -m "Update project files"
git push
```

The GitHub repository then contains the latest committed version of the project.

---

## 7. Optional Deployment with Streamlit Community Cloud

Streamlit Community Cloud can host the application using the GitHub repository. This is separate from local execution.

### Deployment procedure

1. Push the required project files to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in and authorize access to the GitHub repository.
4. Choose **Create app**.
5. Select the `Customer_Feedback_Intelligence` repository.
6. Select the `main` branch.
7. Set the main file path to `app.py`.
8. Start deployment and review the build logs.

Streamlit uses `requirements.txt` to install Python dependencies. The repository must also contain the model and vectorizer files, plus any other assets loaded by `app.py`.

### Deployment status

The steps above describe the deployment procedure; they do not by themselves confirm that a public deployment has succeeded. Add the actual GitHub repository URL and deployed Streamlit URL here only after verifying both in a browser.

- **GitHub repository:** Add the verified repository URL.
- **Streamlit application:** Add the verified public application URL after a successful deployment.

If the application is only being run on the Mac, the local address `http://localhost:8501` is not a public deployment URL.

---

## 8. Google Colab Workflow

The notebook is used for model development and artifact generation. Open `Customer_Feedback_Intelligence_Assignment_2.ipynb` in Google Colab and execute its cells in order.

The notebook:

1. Installs and imports the required libraries.
2. Uploads and inspects the customer-review CSV.
3. Cleans the dataset and creates rating-derived sentiment labels.
4. Performs EDA and saves charts.
5. Preprocesses the review text.
6. Splits the data and extracts TF-IDF features.
7. Trains and compares Naive Bayes and Logistic Regression.
8. Evaluates the selected model and exports error examples.
9. Categorizes feedback into six business categories.
10. Saves the model, vectorizer, Streamlit application, README, report, and other outputs.
11. Packages the application files into `Customer_Feedback_Submission.zip` for download.

After the ZIP has been downloaded and extracted on the Mac, use the local execution instructions above. If using GitHub, push the prepared project folder after checking `.gitignore` and the required model files.

---

## 9. Outputs and Evaluation Files

| File | Description |
|---|---|
| `model_comparison.csv` | Accuracy, weighted precision, recall, and F1-score for both models |
| `evaluation_results.csv` | Detailed classification report for the selected model |
| `five_incorrect_predictions.csv` | Up to five incorrectly classified test reviews |
| `confusion_matrix.png` | Confusion matrix for the selected model |
| `confusion_matrix_naive_bayes.png` | Naive Bayes confusion matrix |
| `confusion_matrix_logistic_regression.png` | Logistic Regression confusion matrix |
| `sentiment_distribution.png` | Distribution of sentiment labels |
| `rating_distribution.png` | Distribution of customer ratings |
| `review_length_distribution.png` | Review-length distribution |
| `wordcloud.png` | Frequently occurring review terms |
| `negative_review_words.png` | Frequent terms in negative reviews |
| `category_sentiment.png` | Sentiment counts across feedback categories |
| `negative_feedback_categories.png` | Negative review counts by category |
| `project_summary.json` | Dataset, model, and evaluation summary |

Use the actual values produced by your notebook run in the final report. Do not insert estimated or assumed performance values.

---

## 10. Limitations and Future Improvements

### Limitations

- **Rating-derived labels:** A numerical rating does not always match the sentiment expressed in the review text. Training labels may contain noise.
- **Class imbalance:** Positive, Neutral, and Negative reviews may not be equally represented, which can affect class-wise performance.
- **Domain specificity:** The model is trained on women's clothing reviews. Its performance on unrelated industries has not been established.
- **Rule-based categorization:** Keyword rules may fail to understand context, synonyms, implicit complaints, spelling variations, or multiple topics in one review.
- **Single-category assignment:** The current category function assigns the first matching category rather than multiple categories.
- **TF-IDF context limitations:** TF-IDF does not fully capture context, sarcasm, or relationships between distant words in a sentence.
- **Predicted probability:** The displayed confidence is the classifier's maximum predicted class probability and is not necessarily a calibrated measure of correctness.
- **Evaluation scope:** Test metrics measure performance against rating-derived labels in the held-out portion of this dataset. They do not establish performance against independently human-annotated sentiment.
- **Deployment requirements:** A cloud deployment requires a reachable GitHub repository and all runtime dependencies and model assets. Local execution does not require cloud hosting.

### Possible future improvements

- Create a manually reviewed sentiment test set.
- Improve category classification using labeled data and a supervised classifier.
- Support multi-label categorization for reviews discussing multiple business issues.
- Improve handling of negation, spelling variations, and context.
- Evaluate probability calibration and monitor performance on new reviews.
- Add automated tests and input validation for more robust application behavior.

---

## 11. AI Assistance and External References

AI-assisted development tools were used to support parts of the project, including code organization, implementation guidance, and documentation preparation. The implementation, generated outputs, and final submission should be reviewed and understood by the project author.

External libraries and tools include Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn, WordCloud, Joblib, Google Colab, Git, GitHub, and Streamlit.

Cite the original public dataset page or download source used for this project. Disclose reused code, datasets, external references, and AI assistance in accordance with the assignment instructions.

---

## 12. Author

**Project:** Customer Feedback Intelligence System  
**Author:** Sharoon Joseph  
**Program:** B.Tech Computer Science and Engineering  
**Institution:** Amrita Vishwa Vidyapeetham  
**Project tools:** Python, NLP, Machine Learning, Scikit-learn, Streamlit, Google Colab, Git, and GitHub
