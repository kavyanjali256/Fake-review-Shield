# 🛡️ Fake Review Shield

Fake Review Shield is an AI-powered fake review detection system that identifies suspicious product reviews using DistilBERT and hybrid sentiment analysis.

## 🚀 Features

- Fake/Genuine review classification
- DistilBERT transformer model
- Confidence score prediction
- Hybrid suspicion scoring
- Bulk CSV review analysis with common review-column detection
- Downloadable bulk prediction results
- Interactive Streamlit dashboard

---

## 🧠 Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- Scikit-learn
- Streamlit

---

## 📂 Project Structure

```bash
FakeReviewShield/
│
├── app/
│   ├── main.py
│   ├── predictor.py
│   └── novelty_feature.py
│
├── scripts/
│   ├── preprocess.py
│   ├── train_model.py
│   └── evaluate.py
│
├── models/
├── data/
├── requirements.txt
└── README.md
```

## ⚙️ Complete Installation & Setup Guide

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/kavyanjali256/Fake-review-Shield.git
```

---

### 2️⃣ Navigate to Project Folder

```bash
cd FakeReviewShield
```

---

### 3️⃣ Create Virtual Environment

```bash
python -m venv venv
```

---

### 4️⃣ Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Mac/Linux

```bash
source venv/bin/activate
```

---

### 5️⃣ Install Required Dependencies

```bash
pip install -r requirements.txt
```

---

### 6️⃣ Dataset Setup

- Download an Amazon/Yelp review dataset
- Place the dataset inside:

```bash
data/raw/
```

- Update the dataset filename inside:

```bash
scripts/json_to_csv.py
```

---

### 7️⃣ Convert JSON Dataset to CSV

```bash
python scripts/json_to_csv.py
```

---

### 8️⃣ Preprocess Dataset

```bash
python scripts/preprocess.py
```

---

### 9️⃣ Train DistilBERT Model

```bash
python scripts/train_model.py
```

---

### 🔟 Evaluate Model

```bash
python scripts/evaluate.py
```

---

### 1️⃣1️⃣ Launch Streamlit Application

```bash
streamlit run app/main.py
```

---

## 🌐 Streamlit Features

- Single review analysis
- Bulk CSV review prediction
- Confidence scoring
- Hybrid suspicion analysis
- Interactive dashboard

## 📄 CSV Upload Format

Bulk analysis accepts review text in `review`, `review_text`, `tweet_text`,
`full_text`, `text`, `content`, `comment`, or `message`.

```csv
tweet_text,rating
"The product description matched the item",5
"This review looks copied from another listing",1
```
