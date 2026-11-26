# Book Recommendation System

A content-based book recommender that suggests similar books from a title you liked, or from a free-text description of what you want to read.

## How it works
1. Each book's title, author, genres and description are combined into one text field (genres and author are weighted higher).
2. The text is converted to **TF-IDF** vectors (unigrams and bigrams).
3. **Cosine similarity** ranks all books against the chosen book or text query.
4. Fuzzy title matching handles typos (e.g. `"hobit"` finds *The Hobbit*).

## Setup
```bash
git clone https://github.com/<your-username>/book-recommendation-system.git
cd book-recommendation-system
pip install -r requirements.txt
```

## Usage
Command line:
```bash
python recommender.py --book "Dune" -n 5
python recommender.py --query "dystopian society where the government controls everything"
```

Web app:
```bash
streamlit run app.py
```

## Using a bigger dataset
`books.csv` is a small sample (41 books). To scale up, replace it with any CSV that has the columns `title, author, genres, description` (for example, a Goodreads or Kaggle books dataset after renaming columns).

## Future Work
- Collaborative filtering using user ratings (matrix factorization / SVD)
- Hybrid model combining content and ratings
- Sentence embeddings (e.g. SBERT) instead of TF-IDF
- Book cover images and Goodreads links in the app
