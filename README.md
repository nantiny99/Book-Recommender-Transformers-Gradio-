# Book-Recommender-Transformers-Gradio-
A book recommendation system that enhances traditional methods by incorporating **emotion analysis from book descriptions**, enabling more context-aware and personalized recommendations.

---

## Overview

Most recommendation systems rely on ratings and categories. This project improves upon that by integrating **emotional signals** extracted from text using NLP.

### Pipeline
1. Data preprocessing & feature engineering  
2. Emotion classification (Transformers)  
3. Semantic search (embeddings + vector DB)  
4. Interactive dashboard (Gradio)  

---

## Dataset

- ~6,800 books (`books.csv`)
- Features include:
  - ISBN
  - Title
  - Authors
  - Categories
  - Description
  - Ratings
  - Number of pages
  - Published year
  - Thumbnails  

### Missing Value Handling
- Numerical → median imputation  
- Categorical → fallback values (`"unknown"`, `"uncategorized"`)

### Feature Engineering
```python
age_of_books = 2024 - published_year
```

---

## Data Preprocessing

- Dropped columns with high missing values  
- Cleaned categorical fields  
- Converted `published_year` to integer  
- Generated correlation analysis  

### Insight
- Weak relationship between:
  - ratings
  - number of pages
  - book age  

--> Indicates metadata alone is insufficient for strong recommendations.

---

## Emotion Analysis

- Model: `j-hartmann/emotion-english-distilroberta-base`  
- Library: Hugging Face Transformers  

### Emotions Detected
- anger  
- disgust  
- fear  
- joy  
- sadness  
- surprise  
- neutral  

### Approach
```text
1. Split descriptions into sentences
2. Predict emotion for each sentence
3. Aggregate scores (max per emotion)
4. Assign dominant emotion per book
```

### Key Insight
Sentence-level analysis captures **richer emotional nuance** than full-text classification.

---

## Dashboard

Built with:
- Gradio  
- LangChain  
- Chroma (vector database)  

### Features
- Search books by:
  - emotion
  - category
  - semantic similarity  
- Display:
  - metadata
  - emotion scores
  - thumbnails (with fallback handling)  

---

## Tech Stack

- Python (pandas, numpy, matplotlib, seaborn)  
- Hugging Face Transformers  
- TensorFlow / Keras  
- LangChain  
- Chroma  
- Gradio  

---

## Key Takeaways

- Metadata alone is not enough for meaningful recommendations  
- Emotion-aware features improve personalization  
- Sentence-level NLP improves accuracy  
- Interactive UI enhances usability  

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run emotion analysis
python sentiment_analysis.py

# Launch dashboard
python dashboard.py
```

---

## Disclaimer

This project is for educational and research purposes only.  
It is not optimized for production deployment.
