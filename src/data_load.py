# this module contains the logic for loading the data.

import pandas as pd
import numpy as np

def load_data(file_path):
    csv_data = pd.read_csv(file_path, encoding="ISO-8859-1")
    return csv_data

df = load_data(r"data\tweet_emotions.csv")
# print(df)