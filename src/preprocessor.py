from data_load import df
import nltk
from nltk.stem import WordNetLemmatizer
nltk.download("wordnet")
import re
import string

stop_words = set(nltk.corpus.stopwords.words("english"))
# print(stop_words)
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(pattern=r"http\S+|www\S+|https\S+", repl="", string=text, flags=re.MULTILINE)
    text = re.sub(pattern=r"@\w+", repl="", string=text)
    text = re.sub(pattern=r"#\w+", repl="", string=text)
    text = re.sub(pattern=r"\d+", repl="", string=text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = ' '.join(word for word in text.split() if word not in stop_words)
    text = ' '.join(lemmatizer.lemmatize(word) for word in text.split())
    return text

df['cleaned_content'] = df['content'].apply(func=clean_text)
# print(df)
df.drop(labels=['content'], axis=1, inplace=True)

df = df[df['cleaned_content'].str.strip() != ""]
df['cleaned_content_length'] = df['cleaned_content'].apply(len)
# print(df)
# print(df.shape)

min_length_threshold = 5
original_shape_post_cleaning = df.shape[0]
df = df[df['cleaned_content_length'] >= min_length_threshold]
removed_short_tweets = original_shape_post_cleaning - df.shape[0]
# print(df.shape)
# print(removed_short_tweets)



