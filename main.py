from reader import get_files, read_documents
from index_builder import get_spark, build_positional_index
from tfidf import build_tfidf
from searcher import search
import pandas as pd

OPS = {"1": "PHRASE", "2": "AND", "3": "OR", "4": "AND NOT"}


def print_index(index, paths):
    print("\n========== Positional Index ==========")
    print("Documents:")
    for d, p in paths.items():
        print(f"  {d}: {p}")
    print()
    for term in sorted(index):
        postings = "; ".join(f"{d}: {pos}" for d, pos in index[term].items())
        print(f"{term} -> {postings}")


def print_tables(t):
    print("\n========== Raw TF ==========")
    print(t["raw_tf"].to_string())

    print("\n========== Weighted TF  [1 + log10(TF)] ==========")
    print(t["weighted_tf"].round(4).to_string())

    print("\n========== DF and IDF ==========")
    print(pd.DataFrame({"DF": t["df"], "IDF": t["idf"]}).round(4).to_string())

    print("\n========== TF-IDF  [Weighted TF × IDF] ==========")
    print(t["tfidf"].round(4).to_string())

    print("\n========== Document Vector Lengths ==========")
    for doc, length in t["lengths"].items():
        print(f"  {doc}: {length:.4f}")

    print("\n========== Normalized TF-IDF ==========")
    print(t["normalized"].round(4).to_string())


def main():
    folder = input("Enter folder path: ").strip().strip('"')
    docs, paths, skipped = read_documents(get_files([folder]))

    print(f"\nRead {len(docs)} file(s), skipped {len(skipped)}")
    for path, reason in skipped:
        print(f"  skipped: {path} -> {reason}")
    if not docs:
        return

    spark = get_spark()
    index = build_positional_index(spark, docs)
    spark.stop()

    t = build_tfidf(index, list(docs))
    print(f"The index has {len(index)} unique term(s)")

    print_index(index, paths)
    print_tables(t)

    while True:
        print("\n1=Phrase  2=AND  3=OR  4=AND NOT  0=Exit")
        choice = input("Choose: ").strip()
        if choice == "0":
            break
        if choice not in OPS:
            print("Invalid choice")
            continue

        p1 = input("Phrase 1: ").strip()
        p2 = input("Phrase 2: ").strip() if choice != "1" else ""

        results = search(OPS[choice], p1, p2, index, list(docs), t)
        if not results:
            print("No matching documents")
            continue
        for rank, (doc, score) in enumerate(results, start=1):
            print(f"{rank}. {paths[doc]}   (score={score:.4f})")


if __name__ == "__main__":
    main()