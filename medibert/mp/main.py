from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
from datasets import Dataset, load_dataset
import numpy as np
from sklearn.metrics import classification_report

# 1. Define all entity categories with BIO tags
label_list = [
    "O",
    "B-DISEASE", "I-DISEASE",
    "B-SYMPTOM", "I-SYMPTOM",
    "B-DRUG", "I-DRUG",
    "B-TREATMENT", "I-TREATMENT",
    "B-TEST", "I-TEST",
    "B-BODY_PART", "I-BODY_PART",
    "B-MEDICAL_DEVICE", "I-MEDICAL_DEVICE",
    "B-FINDING", "I-FINDING"
]

# 2. Load BioBERT with updated configuration
model_name = "dmis-lab/biobert-base-cased-v1.2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(label_list),
    id2label={i: label for i, label in enumerate(label_list)},
    label2id={label: i for i, label in enumerate(label_list)}
)

# 3. Sample data preparation (you'll need real medical records)
# This is simplified example - you need properly annotated data

dataset_dowloaded = load_dataset("HUMADEX/english_ner_dataset")



# 4. Dataset preprocessing
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["sentence"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=128
    )
    
    labels = []
    for i, label in enumerate(examples["tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

dataset = dataset_dowloaded['train']
tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# 5. Training setup
training_args = TrainingArguments(
    output_dir="medical-ner-model",
    num_train_epochs=5,
    per_device_train_batch_size=8,
    learning_rate=3e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    logging_dir="./logs"
)

# 6. Metrics calculation
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    return classification_report(
        np.concatenate(true_labels),
        np.concatenate(true_predictions),
        output_dict=True
    )

# 7. Create and run trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=tokenized_dataset,
    compute_metrics=compute_metrics
)

trainer.train()

# 8. Prediction function with entity grouping
def predict_medical_entities(text):
    inputs = tokenizer(
        text.split(),
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    
    outputs = model(**inputs)
    predictions = np.argmax(outputs.logits.detach().numpy(), axis=2)[0]
    
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    entities = []
    current_entity = {"text": "", "type": None, "start": 0, "end": 0}
    
    for i, (token, pred) in enumerate(zip(tokens, predictions)):
        label = label_list[pred]
        
        if label.startswith("B-"):
            if current_entity["text"]:
                entities.append(current_entity)
            current_entity = {
                "text": token.replace("##", ""),
                "type": label[2:],
                "start": i,
                "end": i
            }
        elif label.startswith("I-"):
            if current_entity["type"] == label[2:]:
                current_entity["text"] += token.replace("##", "")
                current_entity["end"] = i
        else:
            if current_entity["text"]:
                entities.append(current_entity)
                current_entity = {"text": "", "type": None}
    
    return entities
