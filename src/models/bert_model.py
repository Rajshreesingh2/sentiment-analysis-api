from typing import List
import torch
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset


class SentimentBERT:
    """DistilBERT fine-tuned for binary sentiment analysis."""

    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.model_name = model_name
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def prepare_dataset(self, texts: List[str], labels: List[int]) -> Dataset:
        """Tokenize and prepare a HuggingFace Dataset."""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
        )
        dataset = Dataset.from_dict(
            {
                "input_ids": encodings["input_ids"],
                "attention_mask": encodings["attention_mask"],
                "labels": labels,
            }
        )
        return dataset

    def train(self, train_dataset: Dataset, val_dataset: Dataset, output_dir: str = "./models"):
        """Fine-tune DistilBERT."""
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir="./logs",
            logging_steps=100,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )

        trainer.train()
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Model saved to {output_dir}")
        return trainer

    def predict(self, texts: List[str]) -> List[dict]:
        """Predict sentiment with confidence scores."""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**encodings)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        results = []
        for pred in probs:
            neg_prob = pred[0].item()
            pos_prob = pred[1].item()
            results.append(
                {
                    "sentiment": "positive" if pos_prob > neg_prob else "negative",
                    "confidence": round(max(neg_prob, pos_prob), 4),
                    "positive_probability": round(pos_prob, 4),
                    "negative_probability": round(neg_prob, 4),
                }
            )
        return results

    def load(self, model_path: str):
        """Load a fine-tuned model from disk."""
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        print(f"Model loaded from {model_path}")
