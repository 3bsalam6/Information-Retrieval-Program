import numpy as np
import pandas as pd
from tokenizer import tokenize


def phrase_match(index, doc_ids, phrase):
    words = tokenize(phrase)
    if not words:
        return set()

    matches = set()
    for doc in doc_ids:
        for start in index.get(words[0], {}).get(doc, []):
            if all(start + i in index.get(w, {}).get(doc, []) for i, w in enumerate(words)):
                matches.add(doc)
                break
    return matches


def similarity(query, t):
    terms = t["normalized"].index
    q = pd.Series(0.0, index=terms)
    for w in tokenize(query):
        if w in q.index:
            q[w] += 1
    safe = q.replace(0, 1)
    q = q.where(q == 0, 1 + np.log10(safe))
    q = q * t["idf"]
    length = np.sqrt((q ** 2).sum())
    if length > 0:
        q = q / length
    return t["normalized"].T.dot(q)


def search(op, p1, p2, index, doc_ids, t):
    m1 = phrase_match(index, doc_ids, p1)

    if op == "PHRASE":
        matched, query = m1, p1
    else:
        m2 = phrase_match(index, doc_ids, p2)
        if op == "AND":
            matched, query = m1 & m2, f"{p1} {p2}"
        elif op == "OR":
            matched, query = m1 | m2, f"{p1} {p2}"
        else:
            matched, query = m1 - m2, p1

    if not matched:
        return []

    scores = similarity(query, t)
    ordered = [d for d in doc_ids if d in matched]
    ranked = scores[ordered].sort_values(ascending=False)
    return list(ranked.items())