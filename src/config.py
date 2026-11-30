"""Конфигурация: пути, seeds, timestamp-имена."""

import os
import random
from datetime import datetime

import numpy as np
import tensorflow as tf
import torch


# ============================================================
# Глобальные константы
# ============================================================
SEED = 42
DATA_DIR = "data"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Фиксируем начальное состояние генераторов, чтобы воспроизводить случайные операции.
# Ключевые слова: seed 42, случайность, воспроизводимость
def set_seeds(seed: int = SEED) -> None:
    """Фиксирует seed для всех библиотек."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Seeds зафиксированы: {seed}")


def timestamped_filename(base: str, ext: str) -> str:
    """Возвращает путь output/<base>_<timestamp>.<ext>."""
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join(OUTPUT_DIR, f"{base}_{ts}.{ext}")