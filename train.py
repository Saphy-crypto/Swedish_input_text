
import torch
import pandas as pd

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed
)

set_seed(42)

MODEL_NAME = "AI-Sweden-Models/ModernBERT-base"

train_df = pd.read_json("training_data.jsonl", lines=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=1,
    problem_type="regression",
    attn_implementation="sdpa"
)

train_dataset = Dataset.from_pandas(
    train_df[["text", "score"]].rename(
        columns={"score": "labels"}
    ),
    preserve_index=False
)


def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=256
    )


tokenized_train = train_dataset.map(
    tokenize,
    batched=True,
    remove_columns=["text"]
)

training_args = TrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=25,
    save_strategy="no",
    report_to="none",
    seed=42,
    data_seed=42,
    fp16=torch.cuda.is_available(),
    optim="adamw_torch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    data_collator=DataCollatorWithPadding(tokenizer)
)

if __name__ == "__main__":
    trainer.train()
    trainer.save_model("./grammar_model")
    tokenizer.save_pretrained("./grammar_model")
