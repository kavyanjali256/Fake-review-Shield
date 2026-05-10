from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

import torch

# Load trained model
model_path = "models/fake_review_model"

tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)

model = DistilBertForSequenceClassification.from_pretrained(
    model_path
)

# Prediction function
def predict_review(review_text):

    inputs = tokenizer(
        review_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        prediction = torch.argmax(
            outputs.logits,
            dim=1
        ).item()

        confidence = torch.softmax(
            outputs.logits,
            dim=1
        ).max().item()

    if prediction == 1:
        label = "Fake Review"
    else:
        label = "Genuine Review"

    return label, confidence