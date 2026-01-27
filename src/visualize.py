from preprocessor import df
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from wordcloud import WordCloud

def word_cloud():
    try:
        all_words = ' '.join([text for text in df['cleaned_content']])
        wc = WordCloud(width=600, height=400, random_state=21, max_font_size=100, background_color="white").generate(all_words)

        plt.figure(figsize=(10, 6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title("Word cloud of cleaned tweets")
        plt.show()

    except Exception as e:
        print(f"Error generating the word cloud: {e}")


# word_cloud()


def bar_plot():
    try:
        sentiment_counts = df['sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['sentiment', 'count']

        fig = px.bar(sentiment_counts, x="sentiment", y="count", labels={"sentiment": "Sentiment", "count": "Number of Tweets"}, color="sentiment", template="plotly_white")
        fig.update_layout(xaxis_title="Sentiment Category", yaxis_title="Number of Tweets")
        fig.show()

    except Exception as e:
        print(f"Error generating the bar plot: {e}")

bar_plot()