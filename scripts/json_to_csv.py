import json
import pandas as pd

reviews = []

file_path = "data/raw/reviews/Amazonreviews.json"

with open(file_path, "r", encoding="utf-8") as file:

    for i, line in enumerate(file):

        # limit for faster training
        if i >= 1000:
            break

        try:
            data = json.loads(line)

            text = data.get("reviewText")
            rating = data.get("overall")

            if text and rating:

                # Simple fake/genuine labeling
                label = 1 if rating >= 4 else 0

                reviews.append({
                    "review": text,
                    "label": label
                })

        except Exception as e:
            print("Error:", e)

df = pd.DataFrame(reviews)

print(df.head())
print("Rows:", len(df))

df.to_csv("data/raw/reviews.csv", index=False)

print("reviews.csv created successfully")