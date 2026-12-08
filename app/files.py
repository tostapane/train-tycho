# How find_files ranks file names: the Python twin of rank() in the app's Files.kt, with the same tests
# (RankTest.kt there, test_app.py here). A change on one side needs the same change on the other.

import re
import unicodedata

MAX_RESULTS = 5              # matches find_files lists
READ_LIMIT = 2000            # characters read_file returns
TEXT_EXTENSIONS = {"txt", "md"}


# "Março_Invoice-2026.PDF" → "marco invoice 2026 pdf": lowercase, no accents, - _ . and spaces alike.
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[-_. \t\n\x0b\f\r]+", " ", text).strip()


# Files whose name matches the query, best first, as (file, close); close = only with typos. Order: the name without
# its extension is the query; the longest run of query words; the most words found; the fewest typos; the shorter name.
def rank(query: str, files: list[dict]) -> list[tuple[dict, bool]]:
    q = normalize(query)
    query_words = [w for w in q.split(" ") if w]
    scored = []
    for file in files:
        original = file["name"]
        name = normalize(original)
        stem = normalize(original.rpartition(".")[0] if "." in original else original)
        name_words = name.split(" ")
        run = longest_run(query_words, name, name_words)
        words = typos = 0
        for word in query_words:
            if word in name_words or (len(word) >= 3 and word in name):
                words += 1
            elif (distance := typo(word, name_words)) is not None:
                typos += distance
                words += 1
        if run or typos:
            scored.append(((q not in (stem, name), -run, -words, typos, len(name)), file, run == 0))
    return [(file, close) for _, file, close in sorted(scored, key=lambda s: s[0])]


# Characters in the longest run of consecutive query words found in the name: 13 for "march invoice" in
# "2026 march invoice final pdf". A run under 3 letters counts only as a whole name word ("cv", not "a" in "data").
def longest_run(words: list[str], name: str, name_words: list[str]) -> int:
    best = 0
    for i in range(len(words)):
        for j in range(i, len(words)):
            phrase = " ".join(words[i:j + 1])
            if len(phrase) > best and phrase in name and (len(phrase) >= 3 or phrase in name_words):
                best = len(phrase)
    return best


# Edits from word to the closest name word, or None if none is close enough: 1 edit for words of 3-5 letters,
# 2 for longer ones. Never for words with digits: 2025 and 2026 are different years.
def typo(word: str, name_words: list[str]) -> int | None:
    if len(word) < 3 or any(c.isdigit() for c in word):
        return None
    allowed = 1 if len(word) <= 5 else 2
    distances = [edits(word, w) for w in name_words if abs(len(w) - len(word)) <= allowed]
    return min((d for d in distances if d <= allowed), default=None)


# Damerau-Levenshtein distance: letters added, removed or changed, or two neighbours swapped.
# "invocie" → "invoice" is 1, "invoce" → "invoice" is 1, "tax" → "fax" is 1.
def edits(a: str, b: str) -> int:
    d = [[i + j if i == 0 or j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]
