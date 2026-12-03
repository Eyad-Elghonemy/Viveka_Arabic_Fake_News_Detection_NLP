import os
from dotenv import load_dotenv

load_dotenv(override=True)

APP_NAME = os.getenv("APP_NAME") or "Viveka"
VERSION = os.getenv("VERSION") or "1.0.0"
SECRET_KEY_TOKEN = os.getenv("SECRET_KEY_TOKEN") or ""

SRC_FOLDER_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_FOLDER_PATH = os.path.join(SRC_FOLDER_PATH, 'assets', 'storage')

CLASSICAL_STORAGE_PATH = os.path.join(STORAGE_FOLDER_PATH, 'classical')
CLASSICAL_DEFAULT_PATH = os.path.join(CLASSICAL_STORAGE_PATH, 'default')
CLASSICAL_ACTIVE_PATH = os.path.join(CLASSICAL_STORAGE_PATH, 'active')

BERT_STORAGE_PATH = os.path.join(STORAGE_FOLDER_PATH, 'bert')
BERT_DEFAULT_PATH = os.path.join(BERT_STORAGE_PATH, 'default')
BERT_ACTIVE_PATH = os.path.join(BERT_STORAGE_PATH, 'active')

CLASSICAL_METHODS = ['bow', 'tfidf', 'skip_gram', 'word2vec', 'dm', 'dbow', 'fasttext']
ALL_METHODS = CLASSICAL_METHODS + ['arabert']

BERT_CHECKPOINT = "aubmindlab/bert-base-arabertv02-twitter"

for p in [CLASSICAL_DEFAULT_PATH, CLASSICAL_ACTIVE_PATH, BERT_DEFAULT_PATH, BERT_ACTIVE_PATH]:
    os.makedirs(p, exist_ok=True)