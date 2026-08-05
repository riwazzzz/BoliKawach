# Notes
# train on the full dataset since cross validation already gave us the eval numbers
# save the result so we dont have to retrain every time

# found this during testing - balatkar (rape) was labeled 1 which made no sense
# balatkari right below it was labeled 4, so clearly a data entry mistake
# correcting it to 5 before training

# random forest with char ngrams won in our cv comparison
# char ngrams matter here because romanized nepali spelling is inconsistent

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

df = pd.read_csv("nepali_hate_speech_cleaned.csv")


fix_mask = df["RawRom"] == "balatkar"
print("Before fix:", df.loc[fix_mask, ["RawRom", "Offensiveness"]].to_dict("records"))
df.loc[fix_mask, "Offensiveness"] = 5
df.loc[fix_mask, "IsTaboo"] = 1
print("After fix:", df.loc[fix_mask, ["RawRom", "Offensiveness"]].to_dict("records"))

X = df["RawRom"].astype(str)
y = df["Offensiveness"].astype(int)

# Winner from 5-fold CV comparison: Random Forest, char n-gram TF-IDF
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)),
    ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
])

pipeline.fit(X, y)
joblib.dump(pipeline, "offensiveness_classifier.joblib")
print("\nSaved offensiveness_classifier.joblib")

# Save the corrected dataset too, since the lexicon matcher needs it
df.to_csv("nepali_hate_speech_cleaned.csv", index=False)
