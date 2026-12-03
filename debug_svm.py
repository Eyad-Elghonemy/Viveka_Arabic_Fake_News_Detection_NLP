import os
import joblib
import pandas as pd

from src.helpers.config import CLASSICAL_DEFAULT_PATH

# حمّل البروسيسور والموديل زي ما الكود بيعملهم
processor = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'processor.pkl'))
svc = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'svm_models', 'svm_bow.pkl'))
bow_vectorizer = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'bow_vectorizer.pkl'))

# نص تجريبي
sample_text = pd.Series(["هذا خبر تجريبي للاختبار"])
clean_text = processor.transform(sample_text)
X = bow_vectorizer.transform(clean_text).toarray()

try:
    probs = svc.predict_proba(X)
    print("predict_proba اشتغلت تمام:", probs)
except Exception as e:
    print("predict_proba فشلت بالخطأ ده:")
    print(type(e).__name__, "-", e)