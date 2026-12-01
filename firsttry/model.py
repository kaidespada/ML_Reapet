import logging
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging
from data import prepare_hf_dataset

# 1. Логи в консоль
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
hf_logging.set_verbosity_info()
hf_logging.enable_default_handler()
hf_logging.enable_explicit_format()

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
SAVE_DIR = "./fire_detection_model"


class TerminalProgressCallback(TrainerCallback):
    """Печатает понятную сводку в терминал после каждой эпохи."""

    def on_epoch_begin(self, args, state, control, **kwargs):
        print(f"\n{'=' * 55}jbd")
        print(f"Старт эпохи {int(state.epoch) + 1} из {int(args.num_train_epochs)}")
        print(f"{'=' * 55}")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            epoch = int(round(state.epoch or 0))
            loss = metrics.get("eval_loss", 0.0)
            acc = metrics.get("eval_accuracy", 0.0)
            f1 = metrics.get("eval_f1", 0.0)
            print(
                f"[Итог эпохи {epoch}] "
                f"val_loss: {loss:.4f} | accuracy: {acc:.4f} | f1: {f1:.4f}"
            )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def train_and_save(csv_path: str = "iot_telemetry_data.csv"):
    print("[1/4] Загрузка и подготовка датасета...")
    dataset = prepare_hf_dataset(csv_path)
    print(f"Train: {len(dataset['train'])} строк | Test: {len(dataset['test'])} строк")

    print(f"[2/4] Загрузка модели и токенизатора ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)

    print("[3/4] Токенизация данных...")
    tokenized_data = dataset.map(tokenize_fn, batched=True)

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=15,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_steps=5,
        save_total_limit=3,
        logging_strategy="steps",
        logging_steps=10,             
        logging_first_step=True,       
        disable_tqdm=False,            
        report_to="none",              
    )

    # training_args = TrainingArguments(
    #     output_dir="./results",
    #     num_train_epochs=2,              # Чисто проверить работу пайплайна
    #     per_device_train_batch_size=32,
    #     per_device_eval_batch_size=64,
    #     eval_strategy="epoch",
    #     save_strategy="epoch",           # Сохраняем чекпоинт после каждой эпохи
    #     save_steps=1,
    #     save_total_limit=2,
    #     logging_strategy="steps",
    #     logging_steps=10,
    #     logging_first_step=True,
    #     disable_tqdm=False,
    #     report_to="none",
    # )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["test"],
        compute_metrics=compute_metrics,
        callbacks=[TerminalProgressCallback()],
    )

    print("[4/4] Запуск обучения...")
    trainer.train()

    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"\nГотово! Модель сохранена в {SAVE_DIR}")


if __name__ == "__main__":
    train_and_save()
