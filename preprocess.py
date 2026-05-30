import re
import nltk
import pymorphy3 as pymorphy2

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

_morph = pymorphy2.MorphAnalyzer()

_stop_words = set(stopwords.words('russian'))
_stop_words.discard('не')  # сохраняем отрицание

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in _stop_words]
    tokens = [_morph.parse(t)[0].normal_form for t in tokens]
    return ' '.join(tokens)


def preprocess_batch(X):
    return [preprocess_text(t) for t in X]
