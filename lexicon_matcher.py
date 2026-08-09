# Notes
# loads the cleaned word list and matches incoming words against it
# uses fuzzy matching so typos and creative spellings still get caught

# normalize first so we match against the cleaner form
# e.g. "aachi" and "aachii" should both hit the same entry

# 85 was tested manually - low enough to catch typos, high enough to avoid false matches
# returns None if nothing close enough is found

import pandas as pd
from rapidfuzz import process, fuzz

LEXICON_PATH = "nepali_hate_speech_cleaned.csv"
SCORE_CUTOFF = 85  


class LexiconMatcher:
    def __init__(self, lexicon_path=LEXICON_PATH, score_cutoff=SCORE_CUTOFF):
        df = pd.read_csv(lexicon_path)
     
        self.lookup = (
            df.groupby("NormRom")
            .agg({"Offensiveness": "max", "IsTaboo": "max", "Class": "first"})
            .reset_index()
        )
        self.choices = self.lookup["NormRom"].tolist()
        self.score_cutoff = score_cutoff

    def match(self, token):
        """Returns (matched_word, offensiveness, score) or None if no match above cutoff."""
        token = token.lower().strip()
        if not token:
            return None
        result = process.extractOne(
            token, self.choices, scorer=fuzz.ratio, score_cutoff=self.score_cutoff
        )
        if result is None:
            return None
        matched_word, score, idx = result
        row = self.lookup.iloc[idx]
        return {
            "matched_word": matched_word,
            "offensiveness": int(row["Offensiveness"]),
            "is_taboo": bool(row["IsTaboo"]),
            "class": row["Class"],
            "match_score": score,
        }


if __name__ == "__main__":
    matcher = LexiconMatcher()

    test_words = [
        "aachi",       # should exact-match
        "aachii",      # typo of the above - should fuzzy-match
        "balatkar",    # the corrected severe entry
        "balatkaar",   # misspelling of it
        "namaste",     # a normal, non-taboo word - should NOT match
        "ramro",       # "good" in Nepali - should NOT match
    ]

    print(f"{'token':<14} {'matched as':<14} {'offensiveness':<14} {'score':<6}")
    for word in test_words:
        result = matcher.match(word)
        if result:
            print(f"{word:<14} {result['matched_word']:<14} {result['offensiveness']:<14} {result['match_score']:.0f}")
        else:
            print(f"{word:<14} {'(no match)':<14} {'-':<14} {'-'}")
