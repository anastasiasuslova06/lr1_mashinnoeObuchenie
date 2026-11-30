"""Задания 36-37: скользящее окно и скользящее среднее."""

import numpy as np


# Для ряда длины n и окна ширины w получаем n−w+1 полных окон. При 500 значениях и ширине 5 их 496.
# Ключевые слова: скользящее окно, ширина, число окон
def sliding_window(x: np.ndarray, width: int) -> np.ndarray:
    """Возвращает матрицу окон формы (n - width + 1, width)."""
    if width <= 0 or width > len(x):
        raise ValueError("Некорректная ширина окна")
    n = len(x)
    # Каждая строка индексов задаёт одно окно. Начало следующего окна сдвигается на одну позицию.
    idx = np.arange(width)[None, :] + np.arange(n - width + 1)[:, None]
    return x[idx]


# Ключевые слова: скользящее среднее, сглаживание
def moving_average(x: np.ndarray, width: int) -> np.ndarray:
    """Скользящее среднее с окном width."""
    w = sliding_window(x, width)
    # Усредняем значения внутри каждого окна, получая по одному числу на окно.
    return w.mean(axis=1)