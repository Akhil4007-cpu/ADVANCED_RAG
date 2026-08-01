import os
import pandas as pd
SCRIPT_ROOT = os.path.dirname(__file__)
CSV_PATH = os.path.join(os.path.dirname(SCRIPT_ROOT), "data", "tedx.csv")
print(f"Using CSV at: {CSV_PATH}")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def load_csv(path):
    return pd.read_csv(path)


def build_tfidf(df):
    import re
    def clean_text(s: str) -> str:
        s = s or ""
        s = re.sub(r"\s+", " ", s)
        return s.strip().lower()

    texts = (
        df.get("title", "").fillna("")
        + " \n "
        + df.get("description", "").fillna("")
        + " \n "
        + df.get("transcript", "").fillna("")
    ).apply(clean_text)
    vec = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1,2), max_df=0.85, min_df=2)
    mat = vec.fit_transform(texts.tolist())
    return vec, mat


if __name__ == '__main__':
    try:
        df = load_csv(CSV_PATH)
    except Exception as e:
        print(f"Failed to load CSV at {CSV_PATH}: {e}")
        raise SystemExit(1)

    vec, mat = build_tfidf(df)

    queries = [
        "Who is Al Gore",
        "What is quantum computing",
        "climate change solutions",
        "machine learning applications",
        "popular TEDx topics",
        "education reform",
        "public speaking tips",
        "sustainability",
        "AI ethics",
        "data visualization",
    ]

    for q in queries:
        qv = vec.transform([q])
        sims = linear_kernel(qv, mat).flatten()
        topk = sims.argsort()[-3:][::-1]
        print(f"\nQuery: {q}")
        for idx in topk:
            score = sims[idx]
            row = df.iloc[idx]
            title = row.get('title') or row.get('speaker') or f'Row {idx}'
            print(f"  - {title} (score={score:.4f})")
