import pandas as pd
import random

random.seed(42)

original = pd.read_json("data/train.jsonl", lines=True)

nouns = [
    ("hund", "en"), ("katt", "en"),
    ("bil", "en"), ("bok", "en"),
    ("stol", "en"), ("cykel", "en"),
    ("hus", "ett"), ("bord", "ett"),
    ("äpple", "ett"), ("rum", "ett")
]

adjectives = [
    ("fin", "fint"),
    ("stor", "stort"),
    ("liten", "litet"),
    ("gammal", "gammalt"),
    ("ny", "nytt"),
    ("grön", "grönt"),
    ("svart", "svart")
]

subjects = ["Jag", "Hon", "Han", "Vi", "De"]
verbs = ["har", "köper", "ser", "hittar", "äger"]

rows = []

def add(text, score, error):
    rows.append({
        "text": text,
        "score": score,
        "source": "synthetic",
        "error": error
    })

for noun, article in nouns:
    for adj_en, adj_ett in adjectives:
        for verb in verbs:
            subject = random.choice(subjects)

            adjective = adj_en if article == "en" else adj_ett
            wrong_adj = adj_ett if article == "en" else adj_en
            wrong_article = "ett" if article == "en" else "en"

            add(
                f"{subject} {verb} {article} {adjective} {noun}.",
                0.98, "none"
            )

            add(
                f"{subject} {verb} {article} {wrong_adj} {noun}.",
                0.60, "adjective_agreement"
            )

            add(
                f"{subject} {verb} {wrong_article} {adjective} {noun}.",
                0.55, "incorrect_article"
            )

            add(
                f"{subject} {article} {noun} {verb} {wrong_adj}.",
                0.20, "multiple_errors"
            )

activities = [
    "spela fotboll", "läsa böcker",
    "lyssna på musik", "laga mat",
    "studera svenska", "träna på gymmet",
    "titta på film", "köra bil"
]

for subject in subjects:
    for activity in activities:
        add(f"{subject} brukar {activity}.", 0.98, "none")
        add(f"{subject} bruka {activity}.", 0.55, "verb_form")
        add(f"{subject} inte brukar {activity}.", 0.45, "word_order")
        add(f"{subject} brukar inte {activity}.", 0.98, "none")
        add(f"Imorgon ska {subject.lower()} {activity}.", 0.98, "none")
        add(f"Imorgon {subject.lower()} ska {activity}.", 0.45, "word_order")

synthetic = pd.DataFrame(rows)

original["source"] = "AI Sweden starter data"

train_df = pd.concat([
    original[["text", "score", "source", "error"]],
    synthetic
], ignore_index=True)

train_df["error"] = train_df["error"].fillna("none")

train_df = train_df.drop_duplicates(subset=["text"])
train_df = train_df.sample(frac=1, random_state=42)
train_df = train_df.reset_index(drop=True)

train_df.to_json(
    "training_data.jsonl",
    orient="records",
    lines=True,
    force_ascii=False
)

print("Original examples:", len(original))
print("Synthetic examples:", len(synthetic))
print("Total training examples:", len(train_df))

train_df.head(10)