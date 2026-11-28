import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from tokenizer import tokenize


def get_spark():
    spark = SparkSession.builder.master("local[*]").appName("PositionalIndex").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def build_positional_index(spark, docs):
    triples = []
    for doc_id, text in docs.items():
        for pos, term in enumerate(tokenize(text), start=1):
            triples.append((term, doc_id, pos))

    rdd = spark.sparkContext.parallelize(triples)
    grouped = (rdd.map(lambda t: ((t[0], t[1]), t[2]))
                  .groupByKey()
                  .map(lambda x: (x[0][0], (x[0][1], sorted(x[1]))))
                  .groupByKey())

    index = {}
    for term, postings in grouped.collect():
        index[term] = {doc: positions for doc, positions in postings}
    return index