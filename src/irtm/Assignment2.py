"""IRTM Assignment 2 - Programming SubTask 2: bigram index over tweets.

Group members: Rohit Chillara (3864874), Shrey Parmar (3869455), Manmeet Kohli (3827691)

Reused from Assignment 1: tokenizer, document store, postings lists, intersect().
New in Assignment 2: normalization is lowercase only (no stemming/lemmatization),
bigram index (bigram -> sorted list of terms), wildcard query support in _term_iter().
Wildcard matching uses no regular expressions; regex is only used in tokenize()
to clean tweet text, as in Assignment 1.
"""
from __future__ import annotations

import csv
import re
from itertools import islice
from pathlib import Path

import nltk
from nltk.corpus import stopwords


def ensure_nltk(resource, name):
    """Download an NLTK resource if it is not installed yet."""
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(name, quiet=True)


# Must run before the stopword list is loaded below.
ensure_nltk("corpora/stopwords", "stopwords")

# Contractions that stay whole after tokenizing (the 's forms are handled in tokenize()).
CONTRACTIONS = {
    "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
    "haven't", "hasn't", "hadn't", "shouldn't", "can't", "won't", "ain't",
    "i'm", "you're", "we're", "they're",
    "i've", "you've", "we've", "they've", "should've",
    "i'll", "you'll", "he'll", "she'll", "it'll", "we'll", "they'll", "that'll",
    "i'd", "you'd", "he'd", "she'd", "we'd", "they'd",
    "cannot",
}

stop_words = set(stopwords.words("english"))
STOP = stop_words | CONTRACTIONS

documents = dict()       # docID -> Document (tweet data, kept outside the index)
dictionary = dict()      # term -> {"term": ..., "size": ..., "pointer": postings ID}
postings_store = dict()  # postings ID -> PostingsList (separate from the dictionary)
bigrams = dict()         # bigram -> sorted list of dictionary terms containing it


class Document:
    """One tweet and its metadata."""

    def __init__(self, document: dict):
        self.doc_id = document["docID"]
        self.tweet = document["tweet"]
        self.tweet_id = document["tweetID"]
        self.user_id = document["userID"]
        self.user_name = document["userName"]

    def getTweet(self):
        return [self.doc_id, self.tweet_id, self.user_id, self.user_name, self.tweet]


class PostingsList:
    """Sorted list of docIDs for one term; the list position acts as the 'next' pointer."""

    def __init__(self):
        self._ids: list[int] = []

    def add(self, doc_id: int) -> None:
        """Append a docID; docIDs must arrive in ascending order, repeats are ignored."""
        if self._ids:
            if self._ids[-1] == doc_id:
                return
            if self._ids[-1] > doc_id:
                raise ValueError(f"docID {doc_id} after {self._ids[-1]}")
        self._ids.append(doc_id)

    def __len__(self):
        return len(self._ids)

    def __iter__(self):
        return iter(self._ids)          # the intersection must use iterators


def normalize(tokens: list) -> list:
    """Lowercase every token (no stemming, so wildcards match real surface words)."""
    return [t.lower() for t in tokens]


def tokenize(text: str) -> list:
    """Clean a tweet and return its lowercase word tokens without stopwords."""
    no_lines = re.sub(r'\[(?:NEWLINE|TAB)\]', ' ', text)
    no_url = re.sub(r'https?://\S+', ' ', no_lines)
    no_mentions = re.sub(r'(?<!\S)@\S+', ' ', no_url)

    lowered = no_mentions.lower().replace("’", "'")          # curly -> straight apostrophe
    no_poss = re.sub(r"'s(?![a-z0-9])", " ", lowered)        # drop possessive / 's contraction

    # Runs of letters and digits, optionally joined by internal apostrophes (isn't stays one term).
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", no_poss)

    return [w for w in words if w not in STOP]


def add_posting(term: str, doc_id: int) -> None:
    """Add doc_id to the postings of term and keep the dictionary entry in sync."""
    entry = dictionary.get(term)
    if entry is None:
        pid = len(postings_store)                        # next free postings ID
        postings_store[pid] = PostingsList()
        entry = dictionary[term] = {"term": term, "size": 0, "pointer": pid}
    postings = postings_store[entry["pointer"]]
    postings.add(doc_id)
    entry["size"] = len(postings)


# ---------------------------------------------------------------------------
# Bigram index
# ---------------------------------------------------------------------------

def bigram(term: str) -> None:
    """Add one term under each of its bigrams; '$' marks the start and end of the term."""
    padded = "$" + term + "$"                     # separate variable: we store the original term
    for i in range(len(padded) - 1):              # last bigram starts at len-2
        bigrams.setdefault(padded[i:i + 2], set()).add(term)   # set: no duplicates


def bigram_index(terms) -> None:
    """Build the bigram index once from the vocabulary (the dictionary keys)."""
    for term in terms:
        bigram(term)
    for g in bigrams:                             # sorted lists so intersect() can merge them
        bigrams[g] = sorted(bigrams[g])


def query_bigrams(pattern: str) -> list:
    """Bigrams of a wildcard pattern, skipping any bigram that would span a '*'.
    Example: 'vacc*' -> '$vacc*$' -> pieces '$vacc', '$' -> ['$v', 'va', 'ac', 'cc']."""
    grams = []
    for piece in ("$" + pattern + "$").split("*"):
        for i in range(len(piece) - 1):
            g = piece[i:i + 2]
            if g not in grams:
                grams.append(g)
    return grams


def wildcard_candidates(pattern: str) -> tuple[list, list]:
    """Return (query bigrams, candidate terms that contain all of them)."""
    grams = query_bigrams(pattern)
    if not grams:                                 # e.g. a bare '*': nothing to look up
        return grams, []
    lists = []
    for g in grams:
        if g not in bigrams:                      # one bigram never occurs -> no term can match
            return grams, []
        lists.append(bigrams[g])
    lists.sort(key=len)                           # shortest list first, as in query_all()
    result = iter(lists[0])
    for lst in lists[1:]:
        result = intersect(result, iter(lst))     # same merge intersection as for postings
    return grams, list(result)                    # list: the generator can only be read once


def matches(word: str, pattern: str) -> bool:
    """Post-filter without regex: the pieces between '*' must appear in order,
    the first at the start of the word and the last at its end, without overlap."""
    parts = pattern.split("*")
    first, last = parts[0], parts[-1]
    if not word.startswith(first) or not word.endswith(last):
        return False
    pos, end = len(first), len(word) - len(last)
    if end < pos:                                 # prefix and suffix overlap (ab*ba vs aba)
        return False
    for mid in parts[1:-1]:                       # inner pieces, left to right
        k = word.find(mid, pos, end)
        if k == -1:
            return False
        pos = k + len(mid)
    return True


def wildcard_postings(pattern: str) -> tuple[list, list]:
    """Wildcard pattern -> (sorted docIDs of all matching terms (OR over the terms), matched terms).
    Prints bigrams, candidates and matches for the report."""
    grams, candidates = wildcard_candidates(pattern)
    found = [t for t in candidates if matches(t, pattern)]

    print(f"  '{pattern}': bigrams {grams}")
    print(f"    candidates: {len(candidates)} e.g. {candidates[:10]}")
    print(f"    matches:    {len(found)} e.g. {found[:10]}")

    docs = set()
    for t in found:                               # union of the postings of every matching term
        docs.update(postings_store[dictionary[t]["pointer"]])
    return sorted(docs), found                    # sorted: intersect() requires ascending docIDs


# ---------------------------------------------------------------------------
# Indexing and querying
# ---------------------------------------------------------------------------

def index(filename) -> None:
    """Read the tweet file and build the dictionary, postings lists and document store."""
    fieldnames = ["timeStamp", "tweetID", "userID", "userName", "tweet"]
    seen = set()
    rows_read = 0
    dup_rows = 0
    bad_rows = 0

    with open(filename, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, fieldnames=fieldnames, delimiter='\t', restkey="extra")
        for doc_id, row in enumerate(reader, start=1):
            rows_read = doc_id

            tid = row["tweetID"]
            text = row["tweet"]
            if not tid or not text or not text.strip():     # missing fields: discard
                bad_rows += 1
                continue

            if tid in seen:                                  # repeated tweet ID: keep the first
                dup_rows += 1
                continue
            seen.add(tid)

            row["docID"] = doc_id
            documents[doc_id] = Document(row)

            terms = set(normalize(tokenize(text)))           # set: one posting per tweet and term
            for term in terms:
                add_posting(term, doc_id)

    print(f"rows read: {rows_read} | indexed: {len(documents)} | "
          f"duplicate IDs skipped: {dup_rows} | bad rows skipped: {bad_rows}")


def _term_iter(raw: str):
    """Return (iterator over the postings, matched terms) for one query term.
    The iterator is None if the term yields nothing usable.
    Wildcard terms bypass tokenize(), which would strip the '*' and remove stopword pieces."""
    if "*" in raw:
        pattern = raw.strip().lower()             # same normalization as the index
        docs, found = wildcard_postings(pattern)
        return (iter(docs) if docs else None), found

    toks = normalize(tokenize(raw))
    if not toks:                                  # empty after cleaning, or all stopwords
        return None, []
    term = toks[0]                                # a term like "side-effects" yields several; take the first
    entry = dictionary.get(term)
    if entry is None:                             # never indexed
        return None, []
    return iter(postings_store[entry["pointer"]]), [term]


def query(term1: str, term2: str = None) -> tuple:
    """query(term): (docIDs, terms). query(term1, term2): (docIDs containing both, terms1, terms2).
    The term lists show which dictionary terms each query term matched."""
    a, terms1 = _term_iter(term1)
    if term2 is None:
        return ([] if a is None else list(a)), terms1
    b, terms2 = _term_iter(term2)
    if a is None or b is None:                    # AND: a missing term means no results
        return [], terms1, terms2
    return list(intersect(a, b)), terms1, terms2


def query_all(text: str) -> list:
    """AND over all terms of a free-text query; terms missing from the index are skipped.
    Does not support wildcards (tokenize() removes '*'); use query() for those."""
    tokens = set(normalize(tokenize(text)))
    doc_list = [dictionary[t] for t in tokens if t in dictionary]
    doc_list.sort(key=lambda e: e["size"])        # shortest postings list first
    iters = [iter(postings_store[e["pointer"]]) for e in doc_list]
    if not iters:                                 # no usable terms: empty result
        return []

    result = iters[0]
    for it in iters[1:]:
        result = intersect(result, it)
    return list(result)


def intersect(a, b):
    """Merge-intersect two iterators over sorted values (no array-style access).
    Used for docIDs (postings) and for terms (bigram lists)."""
    x = next(a, None)
    y = next(b, None)
    while x is not None and y is not None:
        if x == y:
            yield x
            x = next(a, None)
            y = next(b, None)
        elif x < y:
            x = next(a, None)
        else:
            y = next(b, None)


if __name__ == "__main__":
    index(Path.home() / "ws26/IRTM/tweets.csv")
    bigram_index(dictionary.keys())               # once, after indexing: vocabulary = index keys
    print(f"bigrams: {len(bigrams)}")

    # Four AND queries with wildcards (check the match counts and adjust terms if one is empty).
    runs = [
        ("*ria", "vaccine"),       # (1) wildcard on the left
        ("vacc*", "malaria"),      # (2) wildcard on the right
        ("mal*ia", "vaccine"),     # (3) wildcard between other characters
        ("*vaccin*", "malaria"),   # (4) wildcard on the left and on the right
        ("vaccine", "malaria")
    ]
    for t1, t2 in runs:
        print(f"\nquery('{t1}', '{t2}')")
        hits, terms1, terms2 = query(t1, t2)
        print(f"  matched terms: {t1} -> {terms1[:10]} | {t2} -> {terms2[:10]}")
        print(f"  -> {len(hits)} tweets")
        for doc_id in islice(hits, 5):
            d = documents[doc_id]
            print("   ", d.tweet_id, d.tweet[:120])