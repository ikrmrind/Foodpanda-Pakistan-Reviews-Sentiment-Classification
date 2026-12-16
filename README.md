# Foodpanda Pakistan Reviews: Sentiment Classification

Text classification on 38,433 Google Play reviews of the **foodpanda: food & groceries** app. **I scraped the whole dataset myself** from the Google Play Store, then cleaned it, labelled it with sentiment and topics, and trained models on it. The notebook turns the review text into TF-IDF features and predicts each review's sentiment class. It reaches about **84.6% accuracy** with Logistic Regression.

## Dataset
- **File:** `food_panda_with_sentiment.csv` (38,433 rows, 33 columns)
- **Source:** Google Play Store reviews, in English and Roman Urdu
- **Collection:** all reviews were **scraped by me (Muhammad Ikram)**. This is original data, not copied from another dataset.
- **Contents:** review text, star rating, date, VADER sentiment score and label, topic flags (delivery, payment, price, app/tech, support, rider, food quality), and time features
- **Kaggle:** add your dataset link here

Sentiment classes (`sentiment` column):

| Class | Count |
|---|---|
| positive | 14,896 |
| negative | 13,332 |
| unknown (unsupported language) | 5,898 |
| neutral | 4,307 |

## Workflow
1. **Data collection:** scraped the reviews from the Google Play Store
2. **Exploration:** cross-tabs of sentiment against weekday and time of day
3. **Text cleaning:**
   - fill missing reviews
   - remove URLs, emails, HTML tags, digits and punctuation
   - lowercase
4. **NLP preprocessing:** NLTK English stop-word removal and WordNet lemmatization
5. **Label encoding:** `LabelEncoder` on the `sentiment` column
6. **Feature extraction:** `TfidfVectorizer` with 40,000 features and unigrams plus bigrams
7. **Train/test split:** 80/20, `random_state=42`
8. **Models:**
   - Logistic Regression (`saga` solver)
   - Multinomial Naive Bayes
9. **Evaluation:** accuracy score
10. **Prediction:** the last cells take a typed review and predict its sentiment

## Results
| Model | Accuracy |
|---|---|
| Logistic Regression + TF-IDF | **84.64%** |
| Multinomial Naive Bayes + TF-IDF | see notebook |

## Limitations
- The target labels come from the **VADER** lexicon scores, not human annotation. The model learns to imitate VADER, so the accuracy does not measure agreement with real human sentiment.
- VADER is built for English, so many Roman Urdu reviews fall into the `unknown` class.
- NLTK stop words and the lemmatizer are English-only, so Roman Urdu text is not handled well.
- Only accuracy is reported. Per-class precision and recall (`classification_report`) would show how well the model handles the smaller `neutral` class.
- Reviews are public user-generated text collected for learning and research. Please don't use them to identify individuals.

## Tech stack
Python, pandas, NumPy, scikit-learn, NLTK, seaborn, matplotlib

## How to run
```bash
git clone https://github.com/ikrmrind/Foodpanda-Pakistan-Reviews-Sentiment-Classification.git
pip install pandas numpy scikit-learn nltk seaborn matplotlib jupyter
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
jupyter notebook
```
Place `food_panda_with_sentiment.csv` in the same folder as the notebook, then run all cells.

## Repository structure
```
├── food_panda_sentiment.ipynb
├── food_panda_with_sentiment.csv 
└── README.md
```

## Author
**Muhammad Ikram**, BSCS student. I scraped the data, built the pipeline and trained the models.
