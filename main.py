import time

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware

from src.helpers.config import APP_NAME, VERSION, SECRET_KEY_TOKEN, CLASSICAL_METHODS, ALL_METHODS
from src.controlers.ClassicalTrainer import ClassicalTrainer
from src.controlers.BertTrainer import BertTrainer
from src.models.request import TrainingData, TestingData, QueryText, ResetRequest
from src.models.response import (
    ArenaPrediction, ArenaPredictions, ArenaStatus,
    MethodPrediction, MethodPredictions,
)
from src.processors.validators import TextConstraintError, validate_news_text, validate_news_texts

classical_trainer = ClassicalTrainer()
bert_trainer = BertTrainer()

app = FastAPI(title=APP_NAME, version=VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key_header = APIKeyHeader(name='X-API-Key')


async def verify_api_key(api_key: str = Depends(api_key_header)):
    if not SECRET_KEY_TOKEN or api_key != SECRET_KEY_TOKEN:
        raise HTTPException(status_code=403, detail='You are not authorized')
    return api_key


def _arena_predict(texts):
    classical_results = classical_trainer.predict(texts)   # { method: [ {cls: prob}, ... ] }
    classical_timings = classical_trainer.get_last_inference_timings()  # { method: seconds }

    bert_results = bert_trainer.predict(texts)              # [ {cls: prob}, ... ]
    bert_seconds = bert_trainer.get_last_inference_seconds()

    timings = {**classical_timings, 'arabert': bert_seconds}

    results = []
    for i, text in enumerate(texts):
        predictions = {m: classical_results[m][i] for m in CLASSICAL_METHODS}
        predictions['arabert'] = bert_results[i]
        results.append(ArenaPrediction(text=text, predictions=predictions, timings=timings))
    return results, timings


@app.get("/", tags=["Healthy"])
async def home(api_key: str = Depends(verify_api_key)):
    return {'App_Name': APP_NAME, 'Version': VERSION}


@app.get('/status', tags=['Status'], description='حالة الـ 8 موديلات مع بعض')
async def get_status(api_key: str = Depends(verify_api_key)):
    models = classical_trainer.get_all_statuses()
    models['arabert'] = bert_trainer.get_status()
    return ArenaStatus(models=models)


@app.post('/train', tags=['Training'], description='يدرب موديل واحد بس (method) on-the-fly')
async def train(training_data: TrainingData, api_key: str = Depends(verify_api_key)):
    training_data.texts = _validate_texts(training_data.texts)
    try:
        if training_data.method == 'arabert':
            # Synchronous: by the time this request returns, it has actually
            # finished, so the elapsed time is known right away.
            t0 = time.perf_counter()
            bert_trainer.train(texts=training_data.texts, labels=training_data.labels)
            elapsed = round(time.perf_counter() - t0, 3)
            return {
                'message': f'خلص تدريب {training_data.method}',
                'method': training_data.method,
                'elapsed_seconds': elapsed,
            }

        # Classical models train in the background (a Thread), so the
        # training duration isn't known at request time — it'll show up
        # in evaluation.duration_seconds on /status once the status
        # becomes Model Ready.
        classical_trainer.train(method=training_data.method, texts=training_data.texts, labels=training_data.labels)
        return {
            'message': f'بدأ تدريب {training_data.method} في الخلفية، المدة هتظهر في /status بعد ما يخلص',
            'method': training_data.method,
        }

    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post('/use-default-model', tags=['Training'], description='رجوع موديل (أو الكل) للنسخة الجاهزة من النوتبوك')
async def use_default_model(reset: ResetRequest, api_key: str = Depends(verify_api_key)):
    try:
        if reset.method == 'all':
            for m in CLASSICAL_METHODS:
                classical_trainer.use_default_model(m)
            bert_trainer.use_default_model()
        elif reset.method == 'arabert':
            bert_trainer.use_default_model()
        else:
            classical_trainer.use_default_model(reset.method)

        return {'message': f'تم الرجوع للـ default: {reset.method}'}

    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


def _validate_method(method: str) -> None:
    if method not in ALL_METHODS:
        raise HTTPException(status_code=422, detail=f"method must be one of: {ALL_METHODS}")


def _validate_texts(texts: list) -> list:
    """Apply the Arabic-only + word-count constraint, or raise HTTP 422."""
    try:
        return validate_news_texts(texts)
    except TextConstraintError as e:
        raise HTTPException(status_code=422, detail=str(e))


def _predict_one_method(method: str, texts: list) -> tuple:
    if method == 'arabert':
        predictions = bert_trainer.predict(texts)
        elapsed = bert_trainer.get_last_inference_seconds()
    else:
        predictions = classical_trainer.predict_one_method(texts, method)
        elapsed = classical_trainer.get_last_inference_timings().get(method)
    return predictions, elapsed


@app.post(
    '/predict/{method}',
    tags=['Prediction'],
    description='Predict نص واحد بموديل واحد بس (أسرع - بيشغل موديل واحد مش الـ 8 كلهم)',
)
async def predict_single_method(method: str, query_text: QueryText, api_key: str = Depends(verify_api_key)):
    _validate_method(method)
    text = _validate_texts([query_text.text])[0]
    try:
        predictions, elapsed = _predict_one_method(method, [text])
        return MethodPrediction(text=text, method=method, prediction=predictions[0], elapsed_seconds=elapsed)
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post(
    '/predict-batch/{method}',
    tags=['Prediction'],
    description='Predict batch بموديل واحد بس (أسرع - بيشغل موديل واحد مش الـ 8 كلهم)',
)
async def predict_batch_single_method(method: str, testing_data: TestingData, api_key: str = Depends(verify_api_key)):
    _validate_method(method)
    testing_data.texts = _validate_texts(testing_data.texts)
    try:
        predictions, elapsed = _predict_one_method(method, testing_data.texts)
        results = [
            MethodPrediction(text=text, method=method, prediction=pred, elapsed_seconds=elapsed)
            for text, pred in zip(testing_data.texts, predictions)
        ]
        return MethodPredictions(method=method, results=results, elapsed_seconds=elapsed)
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post('/predict', tags=['Prediction'], description='Predict نص واحد - بيرجع نتائج الـ 8 موديلات مع بعض (أبطأ - استخدم /predict/{method} لو محتاج موديل واحد بس)')
async def predict(query_text: QueryText, api_key: str = Depends(verify_api_key)):
    text = _validate_texts([query_text.text])[0]
    try:
        results, _ = _arena_predict([text])
        return results[0]
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post('/predict-batch', tags=['Prediction'], description='Predict batch - بيرجع نتائج الـ 8 موديلات لكل نص (أبطأ - استخدم /predict-batch/{method} لو محتاج موديل واحد بس)')
async def predict_batch(testing_data: TestingData, api_key: str = Depends(verify_api_key)):
    testing_data.texts = _validate_texts(testing_data.texts)
    try:
        results, timings = _arena_predict(testing_data.texts)
        return ArenaPredictions(results=results, timings=timings)
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))