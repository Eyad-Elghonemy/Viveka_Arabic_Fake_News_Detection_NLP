import os
import json
import copy
import time
import traceback
from datetime import datetime
from typing import List, Dict, Union

import torch
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# PyTorch 2.13's optimizer.step() runs a built-in safety check
# (_accelerator_graph_capture_health_check) that looks up the "current
# accelerator stream" - this touches CUDA even when every tensor involved
# is on CPU, and that touch is exactly what the `spaces` package blocks
# outside an @spaces.GPU-decorated function. This check only matters for
# CUDA graph capture, which we never use (CPU-only training here), so we
# turn it into a no-op.
Optimizer._accelerator_graph_capture_health_check = lambda self, *args, **kwargs: None

try:
    import spaces
    # Short duration for inference (higher priority in the ZeroGPU queue).
    gpu_decorator = spaces.GPU(duration=15)
except ImportError:
    def gpu_decorator(fn):
        return fn

# Training here does NOT use @spaces.GPU. Wrapping it in that decorator
# "fixes" the CUDA init crash, but it also means every training request has
# to wait in line for a real ZeroGPU to be handed out - that's why it was
# stuck on "Training" for minutes on just 6 examples. Training is only one
# epoch on a handful of rows and finishes in seconds on CPU, so there is no
# reason to wait for a GPU at all. Instead, _train_job below uses plain
# PyTorch calls only (no transformers.Trainer, no Accelerate), so it never
# touches torch.cuda and never hits the error that the `spaces` package
# raises for unguarded CUDA calls.
gpu_train_decorator = lambda fn: fn

from src.helpers.config import BERT_DEFAULT_PATH, BERT_ACTIVE_PATH, BERT_CHECKPOINT


class BertTrainer:
    """
    AraBERT. The default model is loaded from the model trained in the notebook.
    On-the-fly training here performs only one fine-tuning epoch (for speed),
    starting from the current active model (or the default if none exists).

    Note: training runs synchronously (the request waits until it finishes),
    not in the background like the classical models.
    """

    def __init__(self) -> None:
        self._status_path = os.path.join(BERT_ACTIVE_PATH, 'status.json')
        self._default_status_path = os.path.join(BERT_DEFAULT_PATH, 'status.json')
        self._is_training = False
        # Last inference time (in seconds), measured in predict(); updated on every call.
        self._last_inference_seconds: float = None

        has_active = os.path.exists(os.path.join(BERT_ACTIVE_PATH, 'config.json'))
        model_dir = BERT_ACTIVE_PATH if has_active else BERT_DEFAULT_PATH

        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        # Matches the notebook's original label encoding: label 0 = true, label 1 = fake.
        # On-the-fly training below re-derives its own label_map, but always keeps
        # 'fake' and 'true' as the sorted string labels, so index 0 -> 'fake' there.
        # To keep BOTH the notebook default model and on-the-fly runs consistent,
        # we fix the label convention to index0='true', index1='fake' and make
        # on-the-fly training follow the same convention explicitly (see train()).
        self._classes = ['true', 'fake']

        if os.path.exists(self._status_path):
            with open(self._status_path) as f:
                self._status = json.load(f)
        elif os.path.exists(self._default_status_path):
            with open(self._default_status_path) as f:
                self._status = json.load(f)
        else:
            self._status = {
                'status': 'Model Ready', 'timestamp': datetime.now().isoformat(),
                'classes': self._classes, 'evaluation': {}, 'source': 'notebook_default'
            }

    def _update_status(self, status: str, evaluation: Dict = {}) -> None:
        self._status = {
            'status': status,
            'timestamp': datetime.now().isoformat(),
            'classes': self._classes,
            'evaluation': evaluation,
            'source': 'on_the_fly' if status == 'Model Ready' and evaluation else self._status.get('source', ''),
        }
        with open(self._status_path, 'w') as f:
            json.dump(self._status, f, indent=2, ensure_ascii=False)

    def get_status(self) -> Dict:
        return self._status

    def is_training(self) -> bool:
        return self._is_training

    # ---------- Training (fine-tune 1 epoch) ----------

    def _tokenize_fn(self, examples):
        return self._tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

    @gpu_train_decorator
    def _train_job(self, train_dataset, test_dataset, started_at: float) -> None:
        # This does NOT use transformers.Trainer. Trainer/TrainingArguments
        # bring in Accelerate, and Accelerate checks for a GPU by itself in
        # several places even when we ask for CPU - that check is exactly
        # what kept crashing with the "Low-level CUDA init" error, since it
        # happens outside the @spaces.GPU-decorated function.
        # Instead, this is a plain, manual PyTorch training loop: only
        # ordinary tensor ops, nothing that looks for a GPU on its own. Since
        # we never call anything cuda-related, there is nothing for `spaces`
        # to block, and no GPU queue to wait in either.
        try:
            self._model.to('cpu')
            self._model.train()

            columns = ['input_ids', 'attention_mask', 'label']
            train_dataset = train_dataset.with_format('torch', columns=columns)
            test_dataset = test_dataset.with_format('torch', columns=columns)

            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=16)
            optimizer = AdamW(self._model.parameters(), lr=5e-5)

            for batch in train_loader:
                optimizer.zero_grad()
                outputs = self._model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['label'],
                )
                outputs.loss.backward()
                optimizer.step()

            self._model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in test_loader:
                    logits = self._model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                    ).logits
                    all_preds.extend(torch.argmax(logits, dim=-1).tolist())
                    all_labels.extend(batch['label'].tolist())

            eval_result = {
                'eval_accuracy': round(float(accuracy_score(all_labels, all_preds)), 4),
                'eval_f1_macro': round(float(f1_score(all_labels, all_preds, average='macro')), 4),
                'duration_seconds': round(time.perf_counter() - started_at, 3),
            }

            os.makedirs(BERT_ACTIVE_PATH, exist_ok=True)
            self._model.save_pretrained(BERT_ACTIVE_PATH)
            self._tokenizer.save_pretrained(BERT_ACTIVE_PATH)

            self._update_status('Model Ready', eval_result)
        except Exception as exc:
            duration = round(time.perf_counter() - started_at, 3)
            # TEMPORARY: include the full traceback so we can see exactly
            # which line is touching CUDA, instead of guessing.
            self._update_status('Training Failed', {
                'error': str(exc),
                'traceback': traceback.format_exc(),
                'duration_seconds': duration,
            })
        finally:
            self._is_training = False

    def train(self, texts: List[str], labels: List[Union[str, int]]) -> None:
        if self._is_training:
            raise Exception("AraBERT fine-tuning is already running")

        # Force the same convention as self._classes: index 0 = 'true', index 1 = 'fake'.
        # This keeps the on-the-fly fine-tuned model consistent with the notebook-trained
        # default model, instead of re-deriving the mapping from sorted(set(labels)).
        fixed_order = ['true', 'fake']

        if all(isinstance(l, int) for l in labels):
            # Caller already passed numeric labels using the project's convention
            # (0 = true, 1 = fake) -> use them as-is.
            int_labels = labels
        else:
            label_map = {cls: i for i, cls in enumerate(fixed_order)}
            unknown = set(labels) - set(label_map)
            if unknown:
                raise ValueError(f"Unknown labels: {unknown}. Expected one of {fixed_order} or 0/1.")
            int_labels = [label_map[l] for l in labels]

        X_train, X_test, y_train, y_test = train_test_split(texts, int_labels, test_size=0.2, random_state=42)

        train_dataset = Dataset.from_dict({'text': X_train, 'label': y_train}).map(self._tokenize_fn, batched=True)
        test_dataset = Dataset.from_dict({'text': X_test, 'label': y_test}).map(self._tokenize_fn, batched=True)

        self._update_status('Training')
        self._is_training = True
        started_at = time.perf_counter()

        try:
            # Deliberately synchronous — the actual training runs inside this
            # same call (no separate Thread, no async), to keep it simple
            # and predictable.
            self._train_job(train_dataset, test_dataset, started_at)
        except Exception as exc:
            # Any exception here (even one raised before we even get inside
            # _train_job's own try/except) must still update the status and
            # release the flag, so status.json doesn't stay stuck on
            # "Training" forever.
            duration = round(time.perf_counter() - started_at, 3)
            self._update_status('Training Failed', {
                'error': str(exc),
                'traceback': traceback.format_exc(),
                'duration_seconds': duration,
            })
            self._is_training = False
            raise

    # ---------- Predict ----------

    @staticmethod
    def _resolve_device() -> str:
        # torch.cuda.is_available() can say True under ZeroGPU even when, this
        # particular time, no real GPU actually got attached - and the first
        # real CUDA call then crashes with "No CUDA GPUs are available". So we
        # don't just trust is_available(): we try one tiny real CUDA op, and
        # fall back to CPU if that fails too.
        if not torch.cuda.is_available():
            return 'cpu'
        try:
            torch.zeros(1, device='cuda')
            return 'cuda'
        except RuntimeError:
            return 'cpu'

    @gpu_decorator
    def _predict_job(self, texts: List[str]):
        # This function has the @spaces.GPU decorator, so ZeroGPU runs it in
        # a separate process. Any `self.x = value` we set in here gets lost
        # once that process ends - only the return value comes back. So we
        # return the elapsed time instead of saving it on self here.
        t0 = time.perf_counter()
        device = self._resolve_device()
        self._model.to(device)
        self._model.eval()
        inputs = self._tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        elapsed = round(time.perf_counter() - t0, 4)

        results = [
            {cls: round(float(p), 3) for cls, p in zip(self._classes, row)}
            for row in probs
        ]
        return results, elapsed

    def predict(self, texts: List[str]) -> List[Dict]:
        results, elapsed = self._predict_job(texts)
        # predict() itself has no decorator, so this runs in the normal
        # process and the value is saved correctly.
        self._last_inference_seconds = elapsed
        return results

    def get_last_inference_seconds(self) -> float:
        """Elapsed time (in seconds) of the last predict() call."""
        return self._last_inference_seconds

    def use_default_model(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(BERT_DEFAULT_PATH)
        self._model = AutoModelForSequenceClassification.from_pretrained(BERT_DEFAULT_PATH)

        if os.path.exists(self._default_status_path):
            with open(self._default_status_path) as f:
                self._status = copy.deepcopy(json.load(f))
        else:
            self._update_status('Model Ready')

        with open(self._status_path, 'w') as f:
            json.dump(self._status, f, indent=2, ensure_ascii=False)