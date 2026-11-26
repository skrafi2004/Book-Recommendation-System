"""
Book Recommendation System (content-based)
------------------------------------------
Recommends books similar to a given book, or matching a free-text query,
using TF-IDF vectors and cosine similarity over title, author, genres and
description.

Usage:
    python recommender.py --book "Dune" -n 5
    python recommender.py --query "survival alone in space with science and humor"
"""
import argparse
import difflib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class BookRecommender:
    def __init__(self, csv_path="books.csv"):
        self.df = pd.read_csv(csv_path).fillna("")
        self.df["genres_clean"] = self.df["genres"].str.replace(";", " ", regex=False)
        # Repeat genres and author so they carry more weight than description words
        self.df["content"] = (
            self.df["title"] + " "
            + (self.df["author"] + " ") * 2
            + (self.df["genres_clean"] + " ") * 3
            + self.df["description"]
        )
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.df["content"])
        self.titles = self.df["title"].tolist()

    def _find_title(self, title):
        match = difflib.get_close_matches(title, self.titles, n=1, cutoff=0.4)
        if not match:
            lowered = [t for t in self.titles if title.lower() in t.lower()]
            match = lowered[:1]
        return match[0] if match else None

    def _format(self, scores, exclude_idx=None, n=5):
        ranked = scores.argsort()[::-1]
        results = []
        for idx in ranked:
            if idx == exclude_idx:
                continue
            row = self.df.iloc[idx]
            results.append({
                "title": row["title"],
                "author": row["author"],
                "genres": row["genres"],
                "score": round(float(scores[idx]), 3),
            })
            if len(results) == n:
                break
        return pd.DataFrame(results)

    def recommend_by_book(self, title, n=5):
        matched = self._find_title(title)
        if matched is None:
            raise ValueError(f"No book found matching '{title}'.")
        idx = self.titles.index(matched)
        scores = linear_kernel(self.matrix[idx], self.matrix).flatten()
        return matched, self._format(scores, exclude_idx=idx, n=n)

    def recommend_by_text(self, query, n=5):
        vec = self.vectorizer.transform([query])
        scores = linear_kernel(vec, self.matrix).flatten()
        return self._format(scores, n=n)


def main():
    parser = argparse.ArgumentParser(description="Book recommender")
    parser.add_argument("--csv", default="books.csv")
    parser.add_argument("--book", help="Title of a book you liked")
    parser.add_argument("--query", help="Describe what you want to read")
    parser.add_argument("-n", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()

    if not args.book and not args.query:
        parser.error("Provide --book or --query")

    rec = BookRecommender(args.csv)
    if args.book:
        matched, results = rec.recommend_by_book(args.book, args.n)
        print(f"\nBecause you liked '{matched}':\n")
    else:
        results = rec.recommend_by_text(args.query, args.n)
        print(f"\nBooks matching: '{args.query}'\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
