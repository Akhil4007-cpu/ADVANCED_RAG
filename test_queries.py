import sys
import os
import pandas as pd
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import load_csv, load_index_if_exists, build_tfidf_index, save_index
from config.settings import CSV_PATH

def test_query(query):
    print(f"Testing query: {query}")
    df = load_csv(CSV_PATH)
    loaded = load_index_if_exists()
    if loaded is not None:
        vectorizer, matrix, texts = loaded
        print("Loaded existing index.")
    else:
        print("Building new index...")
        vectorizer, matrix, texts = build_tfidf_index(df)
        save_index(vectorizer, matrix, texts)
        print("Index built and saved.")

    qv = vectorizer.transform([query])
    from sklearn.metrics.pairwise import linear_kernel
    sims = linear_kernel(qv, matrix).flatten()
    topk = sims.argsort()[-5:][::-1]
    
    if sims[topk[0]] == 0:
        print("No relevant results found.")
    else:
        for idx in topk:
            score = sims[idx]
            row = df.iloc[idx]
            title = row.get("title") or row.get("speaker") or f"Row {idx}"
            print(f"- {title} (score: {score:.3f})")

if __name__ == "__main__":
    queries = [
        "What did Al Gore talk about?",
        "What is the danger of a single story?",
        "Do schools kill creativity?"
    ]
    for q in queries:
        test_query(q)
        print("-" * 40)
