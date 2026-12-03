import re
from sklearn.base import BaseEstimator, TransformerMixin
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer
from nltk.tokenize import word_tokenize


class ArabicTextProcessor(BaseEstimator, TransformerMixin):

    def __init__(self):
        pass

    def fit(self, X, y=None):
        self.stopwords_ = set(stopwords.words('arabic')) | {'ده', 'دي', 'كده', 'اللي', 'ان', 'او'}
        self.stemmer_ = ISRIStemmer()
        return self

    def _stem_word(self, word):
        return self.stemmer_.stem(word)

    def _clean_text(self, text):
        text = re.sub(r'الإدعاء|الكلام|غير صحيح', '', text)
        text = re.sub(r'[^\u0600-\u06FF0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        tokens = [tok.strip() for tok in text.split() if tok.strip() not in self.stopwords_]
        tokens = [re.sub(r'(.)\1{2,}', r'\1', tok) for tok in tokens]

        tokens = word_tokenize(' '.join(tokens))
        tokens = [self._stem_word(tok) for tok in tokens]

        return ' '.join(tokens)

    def transform(self, X, y=None):
        return X.apply(self._clean_text)