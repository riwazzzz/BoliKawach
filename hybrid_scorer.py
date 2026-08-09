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

COMMON_ENGLISH_WORDS = {
    # pronouns
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "whose",

    # articles & determiners
    "a", "an", "the", "this", "that", "these", "those", "each", "every",
    "both", "few", "more", "most", "other", "some", "such", "all", "any",
    "no", "neither", "either", "another", "enough", "much", "many", "several",

    # conjunctions & prepositions
    "and", "but", "or", "nor", "for", "yet", "so", "as", "at", "by", "in",
    "of", "on", "to", "up", "out", "off", "into", "with", "about", "against",
    "between", "through", "during", "before", "after", "above", "below",
    "from", "down", "over", "under", "again", "then", "once", "here", "there",
    "than", "too", "very", "just", "also", "even", "only", "same", "than",
    "until", "unless", "since", "while", "although", "though", "because",
    "if", "when", "where", "why", "how", "whether", "without", "within",
    "along", "following", "across", "behind", "beyond", "plus", "except",
    "around", "near", "among", "per", "upon", "towards", "toward", "onto",

    # common verbs
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "shall", "can", "need", "go", "get", "got", "come", "came", "see", "saw",
    "know", "knew", "think", "thought", "look", "looked", "want", "wanted",
    "give", "gave", "use", "used", "find", "found", "tell", "told", "ask",
    "seem", "feel", "felt", "try", "tried", "leave", "left", "call", "keep",
    "let", "begin", "show", "hear", "play", "run", "move", "live", "believe",
    "hold", "bring", "happen", "write", "provide", "sit", "stand", "lose",
    "pay", "meet", "include", "continue", "set", "learn", "change", "lead",
    "understand", "watch", "follow", "stop", "create", "speak", "read",
    "spend", "grow", "open", "walk", "win", "offer", "remember", "love",
    "consider", "appear", "buy", "wait", "serve", "die", "send", "expect",
    "build", "stay", "fall", "cut", "reach", "kill", "remain", "suggest",
    "raise", "pass", "sell", "require", "report", "decide", "pull", "share",

    # common adjectives
    "good", "great", "new", "old", "high", "low", "big", "small", "large",
    "long", "little", "own", "right", "early", "young", "important", "public",
    "private", "real", "best", "free", "sure", "nice", "true", "short", "open",
    "clear", "hard", "easy", "late", "full", "next", "last", "main", "often",
    "beautiful", "pretty", "gorgeous", "lovely", "cute", "adorable", "amazing",
    "awesome", "wonderful", "fantastic", "incredible", "excellent", "perfect",
    "brilliant", "superb", "fabulous", "stunning", "charming", "elegant",
    "sweet", "kind", "cool", "hot", "happy", "sad", "funny", "angry", "brave",
    "smart", "clever", "wise", "strong", "weak", "fast", "slow", "bright",
    "dark", "light", "heavy", "rich", "poor", "clean", "dirty", "safe",
    "dangerous", "healthy", "sick", "tired", "fresh", "busy", "quiet", "loud",
    "simple", "complex", "special", "different", "similar", "popular", "famous",
    "natural", "normal", "common", "rare", "fine", "fair", "ready", "able",
    "possible", "whole", "bad", "wrong", "serious", "least", "able",

    # common nouns
    "time", "year", "people", "way", "day", "man", "woman", "child", "world",
    "life", "hand", "part", "place", "case", "week", "company", "system",
    "program", "question", "work", "government", "number", "night", "point",
    "home", "water", "room", "mother", "area", "money", "story", "fact",
    "month", "lot", "right", "study", "book", "eye", "job", "word", "business",
    "issue", "side", "kind", "head", "house", "service", "friend", "father",
    "power", "hour", "game", "line", "end", "among", "city", "community",
    "name", "president", "team", "minute", "idea", "body", "information",
    "back", "face", "others", "level", "office", "door", "health", "person",
    "art", "war", "history", "party", "result", "change", "morning", "reason",
    "girl", "guy", "moment", "air", "food", "ago", "car", "ground", "photo",
    "image", "post", "page", "comment", "video", "music", "song", "show",
    "love", "heart", "sister", "brother", "family", "baby", "boy", "king",
    "queen", "star", "sun", "moon", "sky", "road", "school", "class", "teacher",

    # social media / internet slang
    "lol", "omg", "wtf", "lmao", "rofl", "brb", "btw", "imo", "tbh", "fyi",
    "dm", "pm", "rt", "fb", "ig", "yt", "ok", "okay", "yeah", "yep", "nope",
    "haha", "hehe", "hihi", "wow", "yay", "aww", "hmm", "ohh", "ahh", "ugh",
    "oops", "omfg", "ikr", "ngl", "smh", "rip", "gg", "wp", "ty", "thx",
    "pls", "plz", "ur", "u", "r", "b", "c", "k", "np", "no", "yes",
    "hi", "hey", "hello", "bye", "goodbye", "welcome", "thanks", "thank",
    "please", "sorry", "excuse", "congrats", "congratulations",

    # appearance / compliment words commonly used on social media
    "sale", "favorite", "favreid", "fav", "pretty", "gorgeous", "stunning",
    "beautiful", "cute", "adorable", "hot", "sexy", "handsome", "lovely",
    "glowing", "radiant", "flawless", "slay", "slaying", "queen", "king",
    "icon", "goals", "blessed", "aesthetic", "vibe", "vibes", "mood",
    "literally", "totally", "absolutely", "definitely", "certainly", "clearly",

    # numbers & time words
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "first", "second", "third", "last", "next", "today", "yesterday",
    "tomorrow", "now", "always", "never", "sometimes", "often", "usually",
    "already", "still", "yet", "soon", "later", "ago", "recently", "finally",
}

class HybridScorer:
    def __init__(self):
        self.matcher = LexiconMatcher()
        self.classifier = joblib.load(CLASSIFIER_PATH)

    def _tokenize(self, text):
        words = re.findall(r"[a-zA-Z\u0900-\u097F]+", text.lower())
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        return words, bigrams

    def _score_token(self, token, check_classifier):
        # skip classifier for common english words entirely
        if token.lower() in COMMON_ENGLISH_WORDS:
            check_classifier = False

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

    def score_comment(self, text, threshold=3):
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
        "ramro din aaja",                  # clean, should NOT flag
        "yo balatkar jasto kura ho",            # contains the severe word directly
        "timi mula jasta manche hau",      # contains a MISSPELLED severe word
        "tapaiko din ramro hos namaste",        # clean, should NOT flag
    ]

    for comment in test_comments:
        result = scorer.score_comment(comment)
        print(f"\nComment: \"{comment}\"")
        print(f"  Flagged: {result['flagged']}  |  Max severity: {result['max_score']}  |  Trigger: {result['trigger']}")
