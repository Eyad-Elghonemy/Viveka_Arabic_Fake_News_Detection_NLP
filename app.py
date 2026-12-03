try:
    import spaces  # noqa: F401
except ImportError:
    pass

import base64
import io
import os
import sys
from typing import Any

import __main__
import gradio as gr
import nltk
import numpy as np
import pandas as pd
from sklearn.svm import SVC


# Compatibility with old SVM models saved with an sklearn version older
# than 1.9 (before this attribute was added to sklearn itself). The value
# is True because all our models were originally trained with
# probability=True.
if not hasattr(SVC, "_effective_probability"):
    SVC._effective_probability = True

# Support both SRC and src folder names on Linux
try:
    import SRC as _src_package
    sys.modules.setdefault("src", _src_package)
except ModuleNotFoundError:
    import src as _src_package  # noqa: F401
    sys.modules.setdefault("SRC", _src_package)

# Support both SRC and src folder names on Linux
try:
    import SRC as _src_package
    sys.modules.setdefault("src", _src_package)
except ModuleNotFoundError:
    import src as _src_package  # noqa: F401
    sys.modules.setdefault("SRC", _src_package)


# Support both SRC and src folder names on Linux
try:
    import SRC as _src_package
    sys.modules.setdefault("src", _src_package)
except ModuleNotFoundError:
    import src as _src_package  # noqa: F401
    sys.modules.setdefault("SRC", _src_package)

# Download required NLTK resources
for pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

# Register custom processor in __main__ for joblib deserialization
from src.processors.text_processor import ArabicTextProcessor
__main__.ArabicTextProcessor = ArabicTextProcessor

from src.helpers.download_models import download_models_if_needed

download_models_if_needed()

from main import _arena_predict, bert_trainer, classical_trainer
from src.helpers.config import CLASSICAL_METHODS
from src.processors.validators import TextConstraintError, validate_news_text, validate_news_texts


MODEL_NAMES = {
    "bow": "Bag of Words + SVM",
    "tfidf": "TF-IDF + SVM",
    "skip_gram": "Skip-gram + SVM",
    "word2vec": "Word2Vec + SVM",
    "dm": "Doc2Vec DM + SVM",
    "dbow": "Doc2Vec DBOW + SVM",
    "fasttext": "FastText + SVM",
    "arabert": "AraBERT",
}
MODEL_CHOICES = [(label, key) for key, label in MODEL_NAMES.items()]
RESET_CHOICES = [("جميع النماذج (الكل)", "all")] + MODEL_CHOICES
MAX_BATCH_SIZE = 50


def _load_logo_data_uri(path: str = "logo.png") -> str:
    if not os.path.exists(path):
        return ""
    try:
        from PIL import Image

        img = Image.open(path).convert("RGBA")
        arr = np.array(img, dtype=np.float32)
        corners = np.array([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]])
        bg = np.median(corners, axis=0)
        dist = np.max(np.abs(arr[:, :, :3] - bg), axis=2)
        alpha = np.clip((dist - 10.0) / 45.0, 0.0, 1.0) * 255.0
        arr[:, :, 3] = np.minimum(arr[:, :, 3], alpha)

        out = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        bbox = out.getchannel("A").point(lambda p: 255 if p > 18 else 0).getbbox()
        if bbox:
            out = out.crop(bbox)

        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _class_kind(label: Any) -> str | None:
    value = str(label).strip().lower()
    if value in {"fake", "fakes", "false", "misinformation", "fabricated", "مزيف", "كاذب", "مفبرك", "مضلل", "خبر مضلل", "1", "1.0"}:
        return "fake"
    if value in {"true", "real", "verified", "correct", "حقيقي", "صحيح", "خبر حقيقي", "0", "0.0"}:
        return "true"
    return None


def _arabic_verdict(kind: str | None, fallback: str = "") -> str:
    if kind == "fake":
        return "خبر مضلل"
    if kind == "true":
        return "خبر حقيقي"
    return fallback or "غير متاح"


def _probability(scores: dict, kind: str) -> float | None:
    for label, probability in scores.items():
        if _class_kind(label) == kind:
            return round(float(probability) * 100, 1)
    return None


def _stringify_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_keys(item) for item in obj]
    return obj


def _result_payload(result: Any) -> dict:
    return _stringify_keys(result.model_dump())


def _style_verdict_cell(val: Any) -> str:
    text = str(val).strip()
    if text == "خبر حقيقي":
        return "color: #34d399; font-weight: 700; background-color: rgba(52, 211, 153, 0.14);"
    if text == "خبر مضلل":
        return "color: #ff6b6b; font-weight: 700; background-color: rgba(255, 107, 107, 0.14);"
    return "color: #9aa8b5;"


def _style_results_df(df: pd.DataFrame):
    if df.empty:
        return df
    styler = df.style.map(_style_verdict_cell, subset=["التصنيف"])
    prob_cols = [c for c in ["احتمال التضليل (%)", "احتمال الحقيقة (%)"] if c in df.columns]
    if prob_cols:
        styler = styler.format({col: lambda v: "—" if pd.isna(v) else "{:.1f}%".format(v) for col in prob_cols})
    return styler


def _verdict_banner(fake_votes: int, true_votes: int, total_votes: int) -> str:
    if fake_votes > true_votes:
        return (
            '<div class="verdict-banner verdict-fake" dir="rtl">'
            "أغلبية النماذج ترجّح أن الخبر <strong>مضلل</strong> ({} من {})"
            "</div>"
        ).format(fake_votes, total_votes)
    if true_votes > fake_votes:
        return (
            '<div class="verdict-banner verdict-true" dir="rtl">'
            "أغلبية النماذج ترجّح أن الخبر <strong>حقيقي</strong> ({} من {})"
            "</div>"
        ).format(true_votes, total_votes)
    return (
        '<div class="verdict-banner verdict-tie" dir="rtl">'
        "لا يوجد تصويت أغلبي واضح بين النماذج ({} مضلل / {} حقيقي)"
        "</div>"
    ).format(fake_votes, true_votes)


def _single_rows(result: dict) -> tuple[list[dict], list[str]]:
    rows = []
    votes = []
    for method in CLASSICAL_METHODS + ["arabert"]:
        scores = result["predictions"].get(method, {})
        if not isinstance(scores, dict) or not scores or "error" in scores:
            rows.append({
                "النموذج": MODEL_NAMES.get(method, method),
                "التصنيف": "غير متاح",
                "احتمال التضليل (%)": None,
                "احتمال الحقيقة (%)": None,
            })
            continue

        winner = max(scores, key=scores.get)
        kind = _class_kind(winner)
        if kind:
            votes.append(kind)
        rows.append({
            "النموذج": MODEL_NAMES.get(method, method),
            "التصنيف": _arabic_verdict(kind, str(winner)),
            "احتمال التضليل (%)": _probability(scores, "fake"),
            "احتمال الحقيقة (%)": _probability(scores, "true"),
        })
    return rows, votes


def _format_seconds(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.3f}s"
    except (TypeError, ValueError):
        return "—"


def _row_for(method: str, scores: Any, elapsed: float = None) -> tuple[dict, str | None]:
    if not isinstance(scores, dict) or not scores or "error" in scores:
        return {
            "النموذج": MODEL_NAMES.get(method, method),
            "التصنيف": "غير متاح",
            "احتمال التضليل (%)": None,
            "احتمال الحقيقة (%)": None,
            "زمن الاستدلال": _format_seconds(elapsed),
        }, None

    winner = max(scores, key=scores.get)
    kind = _class_kind(winner)
    return {
        "النموذج": MODEL_NAMES.get(method, method),
        "التصنيف": _arabic_verdict(kind, str(winner)),
        "احتمال التضليل (%)": _probability(scores, "fake"),
        "احتمال الحقيقة (%)": _probability(scores, "true"),
        "زمن الاستدلال": _format_seconds(elapsed),
    }, kind


def _pending_row(method: str) -> dict:
    return {
        "النموذج": MODEL_NAMES.get(method, method),
        "التصنيف": "جاري التحليل...",
        "احتمال التضليل (%)": None,
        "احتمال الحقيقة (%)": None,
        "زمن الاستدلال": "—",
    }


def analyze_text(text: str):
    """
    A generator instead of returning one final result: the classical models
    (CPU, very fast) show up right away, while AraBERT's row (ZeroGPU,
    slower especially with a cold start) stays on "analyzing..." until it
    finishes and updates itself.

    This only improves perceived latency, not the total execution time,
    since the computations themselves take the same amount of time.
    """
    if not text or not text.strip():
        raise gr.Error("اكتب نص الخبر أولاً.")

    # Check the Arabic-only + word-count constraint before running anything.
    try:
        clean_text = validate_news_text(text)
    except TextConstraintError as exc:
        raise gr.Error(str(exc))

    # 1) Initial state: every model shows "analyzing..."
    rows = [_pending_row(m) for m in CLASSICAL_METHODS + ["arabert"]]
    yield "", _style_results_df(pd.DataFrame(rows)), {}

    # 2) Classical models (CPU) — cleaning + stemming happens once inside
    #    classical_trainer.predict and is shared across all 7 methods.
    classical_results = classical_trainer.predict([clean_text])
    classical_timings = classical_trainer.get_last_inference_timings()
    votes: list[str] = []
    for i, method in enumerate(CLASSICAL_METHODS):
        row, kind = _row_for(method, classical_results[method][0], classical_timings.get(method))
        rows[i] = row
        if kind:
            votes.append(kind)
    yield "", _style_results_df(pd.DataFrame(rows)), {}

    # 3) AraBERT (ZeroGPU) — arrives on its own and only updates its own row
    bert_scores = bert_trainer.predict([clean_text])[0]
    bert_seconds = bert_trainer.get_last_inference_seconds()
    bert_row, bert_kind = _row_for("arabert", bert_scores, bert_seconds)
    rows[-1] = bert_row
    if bert_kind:
        votes.append(bert_kind)

    fake_votes = votes.count("fake")
    true_votes = votes.count("true")
    headline = _verdict_banner(fake_votes, true_votes, len(votes))
    styled_df = _style_results_df(pd.DataFrame(rows))
    payload = _stringify_keys({
        "text": clean_text,
        "predictions": {
            **{m: classical_results[m][0] for m in CLASSICAL_METHODS},
            "arabert": bert_scores,
        },
        "timings": {**classical_timings, "arabert": bert_seconds},
    })

    yield headline, styled_df, payload


def analyze_batch(raw_texts: str):
    texts = [line.strip() for line in (raw_texts or "").splitlines() if line.strip()]
    if not texts:
        raise gr.Error("أضف خبراً واحداً على الأقل، كل خبر في سطر منفصل.")
    if len(texts) > MAX_BATCH_SIZE:
        raise gr.Error("الحد الأقصى للتحليل هو {} خبراً في المرة الواحدة.".format(MAX_BATCH_SIZE))

    # Check the Arabic-only + word-count constraint for every line.
    try:
        texts = validate_news_texts(texts)
    except TextConstraintError as exc:
        raise gr.Error(str(exc))

    batch_results, batch_timings = _arena_predict(texts)
    payloads = [_result_payload(result) for result in batch_results]
    rows = []
    fake_votes = 0
    true_votes = 0

    for index, result in enumerate(payloads, start=1):
        for method in CLASSICAL_METHODS + ["arabert"]:
            scores = result["predictions"].get(method, {})
            if not isinstance(scores, dict) or not scores or "error" in scores:
                winner = None
                kind = None
            else:
                winner = max(scores, key=scores.get)
                kind = _class_kind(winner)
            fake_votes += kind == "fake"
            true_votes += kind == "true"
            rows.append({
                "#": index,
                "نص الخبر": result["text"],
                "النموذج": MODEL_NAMES.get(method, method),
                "التصنيف": _arabic_verdict(kind, str(winner) if winner is not None else ""),
                "احتمال التضليل (%)": _probability(scores, "fake") if winner is not None else None,
                "احتمال الحقيقة (%)": _probability(scores, "true") if winner is not None else None,
                "زمن الاستدلال (للباتش كله)": _format_seconds(batch_timings.get(method)),
            })

    summary = (
        '<div class="verdict-banner verdict-tie" dir="rtl">'
        'تم تحليل {} خبر عبر {} نماذج (<span style="color:#ff6b6b;font-weight:700;">{} مضلل</span>، '
        '<span style="color:#34d399;font-weight:700;">{} حقيقي</span>).'
        "</div>"
    ).format(len(payloads), len(CLASSICAL_METHODS) + 1, fake_votes, true_votes)
    styled_df = _style_results_df(pd.DataFrame(rows))
    return summary, styled_df, {"results": payloads, "timings": batch_timings}


def _status_dataframe() -> tuple[pd.DataFrame, dict]:
    statuses = classical_trainer.get_all_statuses()
    statuses["arabert"] = bert_trainer.get_status()
    rows = []
    for method in CLASSICAL_METHODS + ["arabert"]:
        status = statuses.get(method, {})
        duration = (status.get("evaluation") or {}).get("duration_seconds")
        rows.append({
            "النموذج": MODEL_NAMES.get(method, method),
            "الحالة": status.get("status", "غير معروف"),
            "المصدر": status.get("source", "—"),
            "مدة التدريب": _format_seconds(duration),
            "آخر تحديث": status.get("timestamp", "—"),
        })
    return pd.DataFrame(rows), _stringify_keys(statuses)


def refresh_status():
    return _status_dataframe()


def _parse_training_samples(raw_text: str, csv_file: Any) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    kinds: list[str] = []

    if csv_file is not None:
        file_path = csv_file if isinstance(csv_file, str) else getattr(csv_file, "name", None)
        if file_path:
            df = pd.read_csv(file_path)
            cols_lower = {c.lower().strip(): c for c in df.columns}
            text_col = cols_lower.get("text") or cols_lower.get("news") or cols_lower.get("content") or df.columns[0]
            label_col = cols_lower.get("label") or cols_lower.get("target") or cols_lower.get("class") or (
                df.columns[1] if len(df.columns) > 1 else None
            )
            if label_col is None:
                raise gr.Error("ملف CSV يجب أن يحتوي على عمودين: text و label.")
            for row_pos, (_, row) in enumerate(df.iterrows(), start=2):  # row 1 is the header
                t = str(row[text_col]).strip()
                k = _class_kind(row[label_col])
                if not t or k not in {"fake", "true"}:
                    continue
                # Check the Arabic-only + word-count constraint on every CSV row.
                try:
                    t = validate_news_text(t)
                except TextConstraintError as exc:
                    raise gr.Error("ملف CSV، السطر {}: {}".format(row_pos, exc))
                texts.append(t)
                kinds.append(k)

    if raw_text and raw_text.strip():
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            sep = "|" if "|" in line else ("\t" if "\t" in line else None)
            if sep is None:
                raise gr.Error("السطر رقم {} يجب أن يفصل بين النص والتصنيف بعلامة | (مثال: نص الخبر | 1).".format(line_no))
            t, raw_label = line.rsplit(sep, 1)
            t = t.strip()
            k = _class_kind(raw_label)
            if not t or k not in {"fake", "true"}:
                raise gr.Error("تصنيف غير مفهوم في السطر رقم {}. استخدم 1/مضلل أو 0/حقيقي.".format(line_no))
            # Check the Arabic-only + word-count constraint on every manual line.
            try:
                t = validate_news_text(t)
            except TextConstraintError as exc:
                raise gr.Error("السطر رقم {}: {}".format(line_no, exc))
            texts.append(t)
            kinds.append(k)

    if len(texts) < 5:
        raise gr.Error("أدخل 5 أمثلة على الأقل لتقسيم التدريب والاختبار بنجاح.")
    if len(set(kinds)) < 2:
        raise gr.Error("يجب أن تحتوي بيانات التدريب على أمثلة من الفئتين معاً (حقيقي ومضلل).")

    return texts, kinds


def train_on_the_fly(method: str, raw_text: str, csv_file: Any):
    if not method:
        raise gr.Error("اختر النموذج المراد تدريبه أولاً.")

    texts, kinds = _parse_training_samples(raw_text, csv_file)

    try:
        if method == "arabert":
            bert_labels = ["fake" if k == "fake" else "true" for k in kinds]
            bert_trainer.train(texts=texts, labels=bert_labels)
        else:
            classical_labels = [1 if k == "fake" else 0 for k in kinds]
            classical_trainer.train(method=method, texts=texts, labels=classical_labels)
    except Exception as exc:
        raise gr.Error(str(exc))

    # AraBERT trains synchronously (the request waits until it finishes, to
    # fit ZeroGPU's requirements), but the classical models keep running in
    # the background.
    if method == "arabert":
        msg = (
            '<div class="verdict-banner verdict-true" dir="rtl">'
            "خلص تدريب <strong>{}</strong> على {} مثالاً."
            "</div>"
        ).format(MODEL_NAMES.get(method, method), len(texts))
    else:
        msg = (
            '<div class="verdict-banner verdict-true" dir="rtl">'
            "بدأ تدريب <strong>{}</strong> في الخلفية على {} مثالاً. اضغط تحديث الحالة لمتابعة الجاهزية."
            "</div>"
        ).format(MODEL_NAMES.get(method, method), len(texts))
    status_df, _ = _status_dataframe()
    return msg, status_df


def reset_default_model(method: str):
    if not method:
        raise gr.Error("اختر النموذج المراد استعادته.")

    try:
        if method == "all":
            for m in CLASSICAL_METHODS:
                classical_trainer.use_default_model(m)
            bert_trainer.use_default_model()
        elif method == "arabert":
            bert_trainer.use_default_model()
        else:
            classical_trainer.use_default_model(method)
    except Exception as exc:
        raise gr.Error(str(exc))

    target_name = "جميع النماذج" if method == "all" else MODEL_NAMES.get(method, method)
    msg = (
        '<div class="verdict-banner verdict-tie" dir="rtl">'
        "تمت استعادة النسخة الافتراضية لـ <strong>{}</strong> بنجاح."
        "</div>"
    ).format(target_name)
    status_df, _ = _status_dataframe()
    return msg, status_df


SAMPLE_TRAIN_DATA = """أعلنت وزارة الصحة إطلاق قوافل طبية مجانية في جميع المحافظات الأسبوع المقبل | 0
وقع البنك المركزي اتفاقية تعاون جديدة لدعم المشروعات الصغيرة والمتوسطة | 0
أصدرت وزارة التربية والتعليم جدول امتحانات الفصل الدراسي الثاني رسمياً | 0
عاجل: شرب الماء الساخن مع الليمون يقضي نهائياً على جميع الفيروسات في ساعتين | 1
تسريب خطير: إلغاء الدراسة في جميع المدارس والجامعات لمدة عام كامل بقرار مفاجئ | 1
اكتشاف معدن نادر في الصحراء يضاعف سرعة الإنترنت مئة مرة مجاناً للجميع | 1"""

# Ready-made (placeholder) examples for the "batch analysis" tab — from the
# same original training dataset (HeshamHaroon/Arabic_fake_news_dataset), so
# there's text ready to try right away, same as the "analyze a news item" tab.
SAMPLE_BATCH_DATA = """خبر منتشر بشكل كبير جدًا بيقول: عاجل/شاهد: أردوغان يعلنها ويمنح جميع مسلمو الإيغور الجنسية التركية وإقامة مجانية دائمة لهم في تركيا.
الصورة الأصلية من مسلسل أمريكي اسمه Unbreakable Kimmy Schmidt، وبدأ عرضه على نتفليكس في عام 2015، ومتاح منه 4 مواسم حتى الآن.
أعلنت وزارة الصحة إطلاق قوافل طبية مجانية في جميع المحافظات الأسبوع المقبل.
عاجل: شرب الماء الساخن مع الليمون يقضي نهائياً على جميع الفيروسات في ساعتين.
تسريب خطير: إلغاء الدراسة في جميع المدارس والجامعات لمدة عام كامل بقرار مفاجئ.
وقع البنك المركزي اتفاقية تعاون جديدة لدعم المشروعات الصغيرة والمتوسطة."""


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@700;800&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  --ink: #e8edf2;
  --muted: #9aa8b5;
  --line: rgba(192, 210, 221, .13);
  --teal: #4dd4bf;
  --amber: #ffbd69;
}
.gradio-container {
  max-width: 1180px !important;
  margin: 0 auto !important;
  color: var(--ink);
  font-family: 'IBM Plex Sans Arabic', sans-serif !important;
  background:
    radial-gradient(900px 480px at 90% -8%, rgba(77,212,191,.13), transparent 62%),
    radial-gradient(800px 460px at 0% 12%, rgba(255,123,120,.10), transparent 60%),
    linear-gradient(160deg, #101820 0%, #111923 55%, #11151d 100%);
}
body { background: #101820 !important; }
.hero {
  padding: 2.1rem 2.4rem;
  border: 1px solid var(--line);
  border-radius: 22px;
  background: linear-gradient(120deg, rgba(28,48,57,.94), rgba(25,34,43,.86));
  box-shadow: 0 24px 70px rgba(0,0,0,.2);
  margin: 1rem 0 1.2rem;
}
.hero-container {
  display: flex;
  align-items: center;
  gap: 24px;
}
.hero-logo {
  height: 112px;
  width: 112px;
  object-fit: contain;
  flex-shrink: 0;
  filter: drop-shadow(0 8px 22px rgba(77, 212, 191, 0.25));
}
.hero-content {
  flex: 1;
}
.hero .eyebrow {
  color: var(--teal);
  font: 600 .76rem 'Space Grotesk', sans-serif;
  letter-spacing: .16em;
}
.hero h1 {
  margin: .35rem 0;
  color: #f3f5f2;
  font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif;
  font-weight: 800;
  font-size: clamp(2.1rem, 5vw, 3.3rem);
  line-height: 1.3;
  letter-spacing: -0.01em;
}
.hero h1 .sep {
  color: rgba(232, 237, 242, .35);
  font-weight: 400;
  margin: 0 .35rem;
}
.hero h1 .sub {
  color: var(--amber);
  font-weight: 700;
}
.hero p { color: #b6c1ca; line-height: 1.9; margin-bottom: 0; }
.hero .ar { direction: rtl; text-align: right; color: #d7e3e3; }
.info-card {
  padding: 1rem 1.15rem;
  border: 1px solid var(--line);
  border-radius: 15px;
  background: rgba(255,255,255,.035);
  line-height: 1.8;
}
.info-card strong { color: var(--teal); }
.verdict-banner {
  padding: 1rem 1.25rem;
  border-radius: 14px;
  font-size: 1.12rem;
  font-weight: 600;
  margin: .6rem 0;
}
.verdict-true {
  color: #34d399;
  background: rgba(52, 211, 153, 0.12);
  border: 1px solid rgba(52, 211, 153, 0.4);
}
.verdict-fake {
  color: #ff6b6b;
  background: rgba(255, 107, 107, 0.12);
  border: 1px solid rgba(255, 107, 107, 0.4);
}
.verdict-tie {
  color: #ffbd69;
  background: rgba(255, 189, 105, 0.12);
  border: 1px solid rgba(255, 189, 105, 0.35);
}
.section-title { color: #f1f3ef; font-weight: 700; }
.gradio-container .tab-nav button { font-family: 'IBM Plex Sans Arabic', sans-serif; }
.gradio-container button.primary {
  border: 0 !important;
  color: #14201f !important;
  font-weight: 700 !important;
  background: linear-gradient(100deg, var(--teal), #9fe2b5) !important;
  box-shadow: 0 10px 28px rgba(77,212,191,.15);
}
.gradio-container button.primary:hover { filter: brightness(1.07); }
.gradio-container textarea, .gradio-container input {
  direction: rtl;
  text-align: right;
}
.gradio-container .wrap, .gradio-container .panel {
  border-color: var(--line) !important;
}
.disclaimer { color: var(--muted); font-size: .88rem; line-height: 1.8; }
footer { display: none !important; }

/* Dropdown (gr.Dropdown) styling: make the arrow icon clearly visible
   and make the whole box feel clickable, not just the small arrow. */
.gradio-container .wrap-inner {
  cursor: pointer;
}
.gradio-container .secondary-wrap,
.gradio-container .icon-wrap {
  cursor: pointer;
}
.gradio-container .icon-wrap svg,
.gradio-container .secondary-wrap svg {
  fill: var(--teal) !important;
  color: var(--teal) !important;
  opacity: 1 !important;
  width: 16px !important;
  height: 16px !important;
}
.gradio-container .wrap-inner:hover,
.gradio-container .wrap-inner:focus-within {
  border-color: var(--teal) !important;
  background: rgba(77, 212, 191, .06) !important;
}

@media (max-width: 768px) {
  .hero-container {
    flex-direction: column;
    text-align: center;
    gap: 16px;
  }
  .hero .ar { text-align: center; }
}
"""

LOGO_URI = _load_logo_data_uri("logo.png")
LOGO_HTML = f'<img src="{LOGO_URI}" class="hero-logo" alt="شعار ڤيڤيكا">' if LOGO_URI else ""

with gr.Blocks(
    title="ڤيڤيكا | مرصد الأخبار",
) as demo:
    gr.HTML(
        f"""
        <header class="hero" dir="rtl">
          <div class="hero-container">
            {LOGO_HTML}
            <div class="hero-content">
              <div class="eyebrow">VIVEKA · ARABIC NEWS ARENA</div>
              <h1>ڤيڤيكا <span class="sep">|</span> <span class="sub">مرصد الأخبار</span></h1>
              <p>قارن بين ثمانية نماذج لمعالجة اللغة العربية، واستكشف احتمالات كل نموذج
                 قبل تكوين صورة أوضح عن الخبر.</p>
              <p class="ar">تحليل آلي للنصوص العربية — وليس بديلاً عن التحقق من المصادر.</p>
            </div>
          </div>
        </header>
        """
    )
    with gr.Row():
        gr.HTML('<div class="info-card" dir="rtl"><strong>08 نماذج</strong><br>سبعة نماذج تقليدية وAraBERT</div>')
        gr.HTML('<div class="info-card" dir="rtl"><strong>عربي</strong><br>مصمم لتحليل الأخبار العربية</div>')
        gr.HTML('<div class="info-card" dir="rtl"><strong>مقارنة مباشرة</strong><br>احتمالات وتصنيف كل نموذج</div>')

    with gr.Tabs():
        with gr.Tab("تحليل خبر"):
            gr.Markdown("### حلّل نصاً واحداً", elem_classes=["section-title"])
            text_input = gr.Textbox(
                label="نص الخبر",
                placeholder="الصق نص الخبر هنا...",
                lines=6,
                elem_id="single-input",
            )
            analyze_button = gr.Button("حلّل الخبر وقارن النماذج", variant="primary")
            gr.Examples(
                # These examples are from the original training dataset (HeshamHaroon/Arabic_fake_news_dataset).
                examples=[
                    ["خبر منتشر بشكل كبير جدًا بيقول: عاجل/شاهد: أردوغان يعلنها ويمنح جميع مسلمو الإيغور الجنسية التركية وإقامة مجانية دائمة لهم في تركيا."],
                    ["الصورة الأصلية من مسلسل أمريكي اسمه Unbreakable Kimmy Schmidt، وبدأ عرضه على نتفليكس في عام 2015، ومتاح منه 4 مواسم حتى الآن."],
                ],
                inputs=text_input,
                label="جرّب مثالاً",
            )
            single_summary = gr.HTML()
            single_table = gr.Dataframe(
                headers=["النموذج", "التصنيف", "احتمال التضليل (%)", "احتمال الحقيقة (%)"],
                label="مقارنة احتمالات النماذج",
                interactive=False,
                wrap=True,
            )
            with gr.Accordion("الاستجابة الكاملة", open=False):
                single_json = gr.JSON(label="نتائج النماذج")
            analyze_button.click(
                analyze_text,
                inputs=text_input,
                outputs=[single_summary, single_table, single_json],
            )
            text_input.submit(
                analyze_text,
                inputs=text_input,
                outputs=[single_summary, single_table, single_json],
            )

        with gr.Tab("تحليل مجموعة"):
            gr.Markdown("### قارن مجموعة أخبار", elem_classes=["section-title"])
            batch_input = gr.Textbox(
                label="خبر واحد في كل سطر",
                placeholder="الصق الأخبار هنا، كل خبر في سطر منفصل...",
                value=SAMPLE_BATCH_DATA,
                lines=10,
            )
            gr.Markdown("الحد الأقصى {} خبراً في الطلب الواحد.".format(MAX_BATCH_SIZE))
            batch_button = gr.Button("حلّل المجموعة", variant="primary")
            batch_summary = gr.HTML()
            batch_table = gr.Dataframe(
                headers=[
                    "#",
                    "نص الخبر",
                    "النموذج",
                    "التصنيف",
                    "احتمال التضليل (%)",
                    "احتمال الحقيقة (%)",
                ],
                label="نتائج كل خبر ونموذج",
                interactive=False,
                wrap=True,
            )
            with gr.Accordion("الاستجابة الكاملة", open=False):
                batch_json = gr.JSON(label="نتائج المجموعة")
            batch_button.click(
                analyze_batch,
                inputs=batch_input,
                outputs=[batch_summary, batch_table, batch_json],
            )

        with gr.Tab("تدريب مباشر (On-the-Fly)"):
            gr.Markdown("### درّب نموذجاً على بيانات جديدة", elem_classes=["section-title"])
            gr.Markdown(
                "أدخل كل مثال في سطر منفصل بصيغة: `نص الخبر | التصنيف` "
                "(استخدم `0` أو `حقيقي` للخبر الصحيح، و`1` أو `مضلل` للخبر الكاذب)، أو ارفع ملف CSV."
            )
            with gr.Row():
                train_method = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value="bow",
                    label="اختر النموذج للتدريب",
                )
                reset_method = gr.Dropdown(
                    choices=RESET_CHOICES,
                    value="all",
                    label="استعادة النسخة الافتراضية",
                )
            train_textbox = gr.Textbox(
                label="بيانات التدريب (5 أمثلة على الأقل من الفئتين)",
                value=SAMPLE_TRAIN_DATA,
                lines=8,
            )
            train_csv = gr.File(
                label="أو ارفع ملف CSV (يحتوي على عمودي text و label)",
                file_types=[".csv"],
            )
            with gr.Row():
                train_button = gr.Button("ابدأ التدريب المباشر", variant="primary")
                reset_button = gr.Button("استعادة النسخة الافتراضية")
                train_refresh_button = gr.Button("تحديث حالة التدريب")
            train_feedback = gr.HTML()
            train_status_table = gr.Dataframe(
                headers=["النموذج", "الحالة", "المصدر", "آخر تحديث"],
                label="حالة النماذج بعد التدريب",
                interactive=False,
                wrap=True,
            )
            train_button.click(
                train_on_the_fly,
                inputs=[train_method, train_textbox, train_csv],
                outputs=[train_feedback, train_status_table],
            )
            reset_button.click(
                reset_default_model,
                inputs=[reset_method],
                outputs=[train_feedback, train_status_table],
            )
            train_refresh_button.click(
                lambda: _status_dataframe()[0],
                outputs=[train_status_table],
            )

        with gr.Tab("حالة النماذج"):
            gr.Markdown("### جاهزية النماذج", elem_classes=["section-title"])
            refresh_button = gr.Button("تحديث الحالة", variant="primary")
            status_table = gr.Dataframe(
                headers=["النموذج", "الحالة", "المصدر", "آخر تحديث"],
                label="حالة كل نموذج",
                interactive=False,
                wrap=True,
            )
            with gr.Accordion("تفاصيل الحالة", open=False):
                status_json = gr.JSON(label="معلومات النماذج")
            refresh_button.click(refresh_status, outputs=[status_table, status_json])
            demo.load(refresh_status, outputs=[status_table, status_json])
            demo.load(lambda: _status_dataframe()[0], outputs=[train_status_table])

    gr.Markdown(
        "قد تختلف نتائج النماذج، والاحتمالات ليست ضماناً لصحة الخبر. "
        "تحقق دائماً من المصدر الأصلي ومصادر مستقلة موثوقة.",
        elem_classes=["disclaimer"],
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=3).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="amber",
            neutral_hue="slate",
        ),
        css=CSS,
    )