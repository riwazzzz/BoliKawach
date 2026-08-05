# Notes
# combines the lexicon lookup and the ml model into one final score

# why max()? if the lexicon says a word is bad, we trust that over the model
# one bad word in a comment should flag the whole thing

# split into single words and word pairs
# pairs are only for the lexicon - the model was only trained on single words

# lexicon is more reliable when it matches, so it takes priority
# but we still run the classifier for words not in the lexicon

# model isnt always confident - if its basically guessing, ignore it
# 0.5 cutoff came from testing, "malai" was getting flagged at only 33% confidence

# flag the comment if the worst word hits severity 4 or above

import re
import joblib
from lexicon_matcher import LexiconMatcher

CLASSIFIER_PATH = "offensiveness_classifier.joblib"


class HybridScorer:
    def __init__(self):
        self.matcher = LexiconMatcher()
        self.classifier = joblib.load(CLASSIFIER_PATH)

    def _tokenize(self, text):
        words = re.findall(r"[a-zA-Z]+", text.lower())
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        return words, bigrams

    def _score_token(self, token, check_classifier):
     
        lex_result = self.matcher.match(token)
        lex_score = lex_result["offensiveness"] if lex_result else 0

        clf_score = 0
        clf_confidence = None
        if check_classifier:
            proba = self.classifier.predict_proba([token])[0]
            clf_confidence = float(proba.max())
            raw_pred = int(self.classifier.classes_[proba.argmax()])
           
            clf_score = raw_pred if clf_confidence >= 0.5 else 0

        final = max(lex_score, clf_score)
        source = "lexicon" if lex_score >= clf_score and lex_result else "classifier"
        return {
            "token": token,
            "score": final,
            "source": source,
            "lexicon_match": lex_result,
            "classifier_prediction": clf_score if check_classifier else None,
            "classifier_confidence": clf_confidence,
        }

    def score_comment(self, text, threshold=4):
        words, bigrams = self._tokenize(text)
        if not words:
            return {"flagged": False, "max_score": 0, "trigger": None, "details": []}

        details = [self._score_token(w, check_classifier=True) for w in words]
        details += [self._score_token(b, check_classifier=False) for b in bigrams]
        worst = max(details, key=lambda d: d["score"])

        return {
            "flagged": worst["score"] >= threshold,
            "max_score": worst["score"],
            "trigger": worst["token"] if worst["score"] >= threshold else None,
            "details": details,
        }


if __name__ == "__main__":
    scorer = HybridScorer()

    test_comments = [
        "ramro din cha aaja",                  # clean, should NOT flag
        "yo balatkar jasto kura ho",            # contains the severe word directly
        "timi balatkaar jasta manche hau",      # contains a MISSPELLED severe word
        "tapaiko din ramro hos namaste",        # clean, should NOT flag
    ]

    for comment in test_comments:
        result = scorer.score_comment(comment)
        print(f"\nComment: \"{comment}\"")
        print(f"  Flagged: {result['flagged']}  |  Max severity: {result['max_score']}  |  Trigger: {result['trigger']}")
