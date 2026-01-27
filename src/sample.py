from preprocessor import df
from ml_model import model_results
import pandas as pd
from preprocessor import clean_text



sample_tweets = pd.DataFrame({
    "tweet_id": [1956967666, 1956967789, 1956972097],
    "content": ["Layin n bed with a headache  ughhhh...waitin on your call...", "wants to hang out with friends SOON!", "Wondering why I'm awake at 7am,writing a new song,plotting my evil secret plots muahahaha...oh damn it,not secret anymore",]
})

# print(sample_tweets)

try:
    sample_tweets["cleaned_content"] = sample_tweets['content'].apply(clean_text)
    best_model_name = max(model_results, key=lambda name: model_results[name]['f1_score'])
    best_pipeline = model_results[best_model_name]['model']

    predictions = best_pipeline.predict(sample_tweets['cleaned_content'])
    sample_tweets['predicted_sentiment'] = predictions

    print(sample_tweets[['content', 'predicted_sentiment']].to_string())

except Exception as e:
    print(f"An error occurred while making predictions on the sameple tweets.")
