def sentiment_rating_mismatch(review, confidence):

    review = review.lower()

    suspicious_words = [
        "worst",
        "fake",
        "terrible",
        "useless",
        "bad"
    ]

    positive_words = [
        "amazing",
        "excellent",
        "perfect",
        "great",
        "love"
    ]

    suspicious_score = 0

    for word in suspicious_words:
        if word in review:
            suspicious_score += 1

    for word in positive_words:
        if word in review:
            suspicious_score -= 1

    # Combine with model confidence
    final_score = confidence + (suspicious_score * 0.1)

    return round(final_score, 2)