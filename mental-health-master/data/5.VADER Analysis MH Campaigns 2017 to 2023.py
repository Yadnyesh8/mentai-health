#!/usr/bin/env python
import numpy as np
import pandas as pd
import IPython
import re
import seaborn as sns
import matplotlib.pyplot as plt
import nltk
from nltk import sent_tokenize
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
lemmatizer=WordNetLemmatizer()
from nltk.stem.porter import PorterStemmer
import string
import re
import wordcloud as WordCloud
from wordcloud import WordCloud
from textblob import TextBlob
from emot.emo_unicode import UNICODE_EMOJI
from emot.emo_unicode import EMOTICONS_EMO
import sys
sys.path.insert(0, '../../_functions_')
from functions_EDA import *
from fx_NLP import *
df = pd.read_csv('../datasets/MH_Campaign_Tweets_Tokenised_1723.csv')
df_copy =df.copy()
df.info()
df.iloc[310815,:].tweet
df.iloc[310815,:].processed_tweet
df.iloc[310815,:].tweet_emoji_punc
def get_tweet_versions(df,index):
    original_tweet=df.iloc[index,:].tweet
    processed_tweet=df.iloc[index,:].processed_tweet
    tokenised_tweet=df.iloc[index,:].tokenised_tweet
    tweet_emoji_punc=df.iloc[index,:].tweet_emoji_punc
    return{'original_tweet': original_tweet,
           'Tweet without stopwords, punctuation or emojis': processed_tweet,
           'tokenised_tweet': tokenised_tweet,
           'tweet with punctuation and emojis': tweet_emoji_punc}
get_tweet_versions(df,56789)
analyzer = SentimentIntensityAnalyzer()
def get_sentiment_scores(text):
    scores = analyzer.polarity_scores(text)
    return scores
df['sentiment_scores'] = df['tweet'].apply(get_sentiment_scores)
df['compound_score'] = df['sentiment_scores'].apply(lambda x: x['compound'])
df.to_csv('MH_Campaign_Tweets_Sentiment_Scored_1723.csv')
df = pd.read_csv('../datasets/MH_Campaign_Tweets_Sentiment_Scored_1723.csv')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
df.groupby('campaign')['compound_score'].mean().plot(kind='bar', color='#72C4C0')
plt.xlabel('Campaign')
plt.ylabel('Sentiment Score')
plt.title('Average Sentiment Scores by Campaign')
plt.show()
df.groupby(df['year'])['compound_score'].mean().plot(kind='bar',color='#97288F')
plt.xlabel('Year')
plt.ylabel('Sentiment Score')
plt.title('Sentiment Scores for EDAW Tweets by Year')
plt.show()
import matplotlib.pyplot as plt
import seaborn as sns
df = df[(df['campaign'] == 'EDAW') | (df['campaign'] == 'MHAW')]
sns.boxplot(x='campaign', y='compound_score', hue='year', data=df)
plt.title('Sentiment Scores by Campaign and Year')
plt.xlabel('Campaign')
plt.ylabel('Sentiment Score')
plt.legend(bbox_to_anchor=(1.05, 0.5), loc='center left')
def pos_neg_wc(df, campaign, year= None , custom_stopwords=[]):
    if year is not None:
        df = df[(df['campaign'] == campaign) & (df['year'] == year)]
    else:
        df = df[df['campaign'] == campaign]
    df = df.sort_values(by='compound_score')
    top_positive_tweets = df[df['compound_score'] > 0]['processed_tweet'][-2000:]
    top_negative_tweets = df[df['compound_score'] < 0]['processed_tweet'][:2000]
    positive_tweets_str = ' '.join(top_positive_tweets)
    negative_tweets_str = ' '.join(top_negative_tweets)
    stopwords = nltk.corpus.stopwords.words('english')
    if custom_stopwords is not None:
        stopwords.extend(custom_stopwords)
    colors = ["#97288F","#72C4C0","#402248"]
    def get_word_color(word, *args, **kwargs):
        hash_value = hash(word)
        color_index = hash_value % len(colors)
        return colors[color_index]
    width, height = 1920, 1080
    wordcloud = WordCloud(width=width, height=height, background_color='white', stopwords=stopwords,
                          colormap='cool', color_func=get_word_color).generate(positive_tweets_str)
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'Top 2000 Most Positive {campaign} Tweets {year}')
    plt.show()
    wordcloud = WordCloud(width=width, height=height, background_color='white', stopwords=stopwords,
                          colormap='cool', color_func=get_word_color).generate(negative_tweets_str)
    fig, ax = plt.subplots(figsize=(width/100, height/100))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'Top 2000 Most Negative {campaign} Tweets {year}')
    plt.show()
pos_neg_wc(df, 'EDAW', year=None, custom_stopwords=['u','edaw','support','disorders','beated','thank','nedawareness',
                                                    'edrecovery','EatingDisorderAwarenessWeek','disordereating','help',
                                                    'recovery','Recovery','Hope','hope','anorexia','bulima','binge','nervosa',
                                                    'https','eatingdisorder','eating','disorder','amp','t','co',
                                  'EatingDisordersAwarenessWeek','awareness','week','s','ED','eatingdisorders',
                                         'MentalHealthAwarenessWeek', 'Mental','Health','mentalhealth','national','people',
                                                   'bulimia'])
df['compound_score'].value_counts()
EDAW=df[df['campaign']=='EDAW']
df_pos = EDAW.loc[EDAW.compound_score >= 0.95]
df_pos
pos_tweets = df_pos['tweet'].tolist()
pos_tweets
df_neg = EDAW.loc[EDAW.compound_score < 0.0]
neg_tweets = df_neg['tweet'].tolist()
neg_tweets
len(df_neg['tweet'])
df_pos['tweet_length'] = df_pos['tweet'].apply(len)
df_neg['tweet_length'] = df_neg['tweet'].apply(len)
df_neg['tweet_length']
sns.set_style("whitegrid")
plt.figure(figsize=(8,5))
sns.distplot(df_pos['tweet_length'], kde=True, bins=50, color='green')
sns.distplot(df_neg['tweet_length'], kde=True, bins=50, color='coral')
plt.title('\nDistribution Plot for Length of Tweets\n')
plt.legend(['Positive Comments', 'Negative Comments'])
plt.xlabel('\nTweet Length')
plt.ylabel('Percentage of Tweets\n');
pos_tweets[10:15]
neg_tweets[10:15]
from sklearn.feature_extraction.text import CountVectorizer
from yellowbrick.text.freqdist import FreqDistVisualizer
from yellowbrick.style import set_palette
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
nltk.download('stopwords')
en_stopwords = stopwords.words('english')
custom_stopwords = ['recovery','one','get','ed','edaw','beated','eatingdisorderawarenessweek','people',
                    'eatingdisordersawarenessweek','health','mental','https', 'eatingdisorder', 'eating',
                    'disorder', 'amp', 't', 'co', 'EatingDisordersAwarenessWeek', 'awareness', 'week', 's',
                    'ED', 'eatingdisorders', 'MentalHealthAwarenessWeek', 'Mental', 'Health', 'mentalhealth',
                    'EDAW2017', '0H4TYXsBai', 'beatED', 'EDAW2018', 'disorders', 'EatingDisorderAwarenessWeek',
                    'EDAW2019', 'EDAW2020', 'EDAW', 'BH', 'beatED', 'EDAW2021', 'EDAW2023', 'National', 'NedAwareness',
                   'EDAW2022',"national","anorexia","edaw2017","edaw2018","edaw2019","binge","bulimia","edaw2022",
                    "nedawareness","edaw2023","uk"]
stopwords = custom_stopwords + en_stopwords
vectorizer = CountVectorizer(stop_words=stopwords)
docs = vectorizer.fit_transform(neg_tweets)
features = vectorizer.get_feature_names()
vectorizer.get_feature_names()
visualizer = FreqDistVisualizer(features=features, n=30,color='#D80D2B',title='30 Most Frequent Words Used in Negative Sentiment Tweets Related to EDAW')
visualizer.fit(docs)
visualizer.poof();
docs = vectorizer.fit_transform(pos_tweets)
docs
features = vectorizer.get_feature_names()
visualizer = FreqDistVisualizer(features=features, n=30, color='#72C4C0',title='30 Most Frequent Words Used in Positive Sentiment Tweets Related to EDAW')
visualizer.fit(docs)
visualizer.poof();
import emot
emot_obj = emot.emot()
def extract_emoticons(text):
  res = emot_obj.emoji(text)
  return res['value']
EDAW_neg = df[(df['campaign'] == 'EDAW') & (df['compound_score'] < -0.5)]
EDAW_pos = df[(df['campaign'] == 'EDAW') & (df['compound_score'] > 0.5)]
EDAW_neu = df[(df['campaign'] == 'EDAW') & (df['compound_score'] == 0)]
EDAW_neg['emoticons'] = EDAW_neg['tweet'].apply(extract_emoticons)
EDAW_pos['emoticons'] = EDAW_pos['tweet'].apply(extract_emoticons)
EDAW_neu['emoticons'] = EDAW_neu['tweet'].apply(extract_emoticons)
from collections import Counter
import collections
EDAW_neg['emoticons'].apply(lambda x: collections.Counter(x))
EDAW_neg['emoticons'].apply(lambda x: collections.Counter(x))
EDAW_neu['emoticons'].apply(lambda x: collections.Counter(x))
combined_counts_neg = sum(EDAW_neg['emoticons'].apply(lambda x: collections.Counter(x)), collections.Counter())
combined_counts_pos = sum(EDAW_pos['emoticons'].apply(lambda x: collections.Counter(x)), collections.Counter())
combined_counts_neu = sum(EDAW_neu['emoticons'].apply(lambda x: collections.Counter(x)), collections.Counter())
emoji_dict_neg = dict(combined_counts_neg)
emoji_dict_pos = dict(combined_counts_pos)
emoji_dict_neu = dict(combined_counts_neu)
sorted_emoji_dict_neg = dict(sorted(emoji_dict_neg.items(), key=lambda x: x[1], reverse=True))
sorted_emoji_dict_neu = dict(sorted(emoji_dict_neu.items(), key=lambda x: x[1], reverse=True))
sorted_emoji_dict_pos = dict(sorted(emoji_dict_pos.items(), key=lambda x: x[1], reverse=True))
from plotly.subplots import make_subplots
d = {k: v for i, (k, v) in enumerate(sorted_emoji_dict_neg.items()) if i < 20}
e = {k: v for i, (k, v) in enumerate(sorted_emoji_dict_pos.items()) if i < 20}
f = {k: v for i, (k, v) in enumerate(sorted_emoji_dict_neu.items()) if i < 20}
dfneg = pd.DataFrame(list(d.items()), columns=['Emojis', 'Count'])
dfpos = pd.DataFrame(list(e.items()), columns=['Emojis', 'Count'])
dfneu = pd.DataFrame(list(f.items()), columns=['Emojis', 'Count'])
dfneg.groupby('Emojis').sum()['Count'].sort_values(ascending=False).reset_index()
dfpos.groupby('Emojis').sum()['Count'].sort_values(ascending=False).reset_index()
dfneu.groupby('Emojis').sum()['Count'].sort_values(ascending=False).reset_index()
fig = make_subplots(rows=1, cols=3, subplot_titles=('Negative Tweets', 'Positive Tweets', 'Neutral Tweets'))
data1 = [go.Bar(x=dfneg['Emojis'], y=dfneg['Count'])]
layout1 = go.Layout(title='20 Most Common emojis in negative EDAW tweets')
fig.add_trace(go.Bar(x=dfneg['Emojis'], y=dfneg['Count']), row=1, col=1)
fig.update_xaxes(title_text="Emojis",row=1, col=1)
fig.update_yaxes(title_text="Count",row=1, col=1)
fig.update_layout(layout1)
data2 = [go.Bar(x=dfpos['Emojis'], y=dfpos['Count'])]
layout2 = go.Layout(title='20 Most Common emojis in positive EDAW tweets')
fig.add_trace(go.Bar(x=dfpos['Emojis'], y=dfpos['Count']), row=1, col=2)
fig.update_xaxes(title_text="Emojis", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
fig.update_layout(layout2)
data3 = [go.Bar(x=dfneu['Emojis'], y=dfneu['Count'])]
layout3 = go.Layout(title='20 Most Common emojis in neutral EDAW tweets')
fig.add_trace(go.Bar(x=dfneu['Emojis'], y=dfneu['Count']), row=1, col=3)
fig.update_xaxes(title_text="Emojis",row=1, col=3)
fig.update_yaxes(title_text="Count",row=1, col=3)
fig.update_layout(layout3)
fig.show()
data = [go.Bar(x=dfneg['Emojis'], y=dfneg['Count'])]
layout = go.Layout(title='20 most common emojis in negative tweets')
fig = go.Figure(data=data, layout=layout)
iplot(fig)
data = [go.Bar(x=dfpos['Emojis'], y=dfpos['Count'])]
layout = go.Layout(title='20 most common emojis in positive tweets')
fig = go.Figure(data=data, layout=layout)
iplot(fig)
