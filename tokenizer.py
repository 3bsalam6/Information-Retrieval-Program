import re
import unicodedata
import regex

CJK = r"\p{Han}|\p{Hiragana}|\p{Katakana}"

TOKEN_RE = regex.compile(rf"{CJK}|(?:(?!{CJK})[\p{{L}}\p{{M}}\p{{N}}])+")

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = ARABIC_DIACRITICS.sub("", text)
    text = (text.replace("أ", "ا").replace("إ", "ا")
                .replace("آ", "ا").replace("ى", "ي"))
    return text.casefold()


def tokenize(text):
    return TOKEN_RE.findall(normalize(text))