
import argparse
import json
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "saphyTheGoat/swedish-grammar-scorer"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        attn_implementation="sdpa"
    )
    model = model.to(device).eval()
    return tokenizer, model


@torch.no_grad()
def predict(texts, tokenizer, model, batch_size=16):
    scores = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        ).to(device)

        predictions = model(**inputs).logits.squeeze(-1)
        scores.extend(predictions.clamp(0, 1).cpu().tolist())

    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score Swedish grammatical correctness."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=MODEL)

    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    tokenizer, model = load_model(args.model)

    scores = predict(
        [row["text"] for row in rows],
        tokenizer,
        model
    )

    with open(args.output, "w", encoding="utf-8") as f:
        for row, score in zip(rows, scores):
            f.write(json.dumps({
                "id": row["id"],
                "score": float(score)
            }) + "\n")
