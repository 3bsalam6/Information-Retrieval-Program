import numpy as np
import pandas as pd


def build_tfidf(index, doc_ids):
    raw_tf = pd.DataFrame(0, index=sorted(index), columns=doc_ids)
    for term, postings in index.items():
        for doc, positions in postings.items():
            raw_tf.loc[term, doc] = len(positions)

    safe = raw_tf.replace(0, 1)
    weighted_tf = raw_tf.where(raw_tf == 0, 1 + np.log10(safe))

    df = (raw_tf > 0).sum(axis=1)
    idf = np.log10(len(doc_ids) / df)

    tfidf = weighted_tf.mul(idf, axis=0)

    lengths = np.sqrt((tfidf ** 2).sum(axis=0))

    normalized = tfidf.div(lengths.replace(0, np.nan), axis=1).fillna(0)

    return {
        "raw_tf": raw_tf,
        "weighted_tf": weighted_tf,
        "df": df,
        "idf": idf,
        "tfidf": tfidf,
        "lengths": lengths,
        "normalized": normalized,
    }