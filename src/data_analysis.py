# this module contains the logic for data analysis
from data_load import df
import pandas as pd
import numpy as np

print(df.info())
# check for missing values in the dataset
print(df.isnull().sum())
# check unique tweet_ids
unique_tweet_ids = df['tweet_id'].unique()
print(len(unique_tweet_ids))

sentiment_count = df['sentiment'].value_counts()
print(sentiment_count)

content_length = df['content'].apply(len)
print(content_length)


