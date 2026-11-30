"""Задания 8, 9, 12: пропуски, NumPy, разбиение."""

import numpy as np
import pandas as pd

from src.data_loader import check_data_quality


# drop удаляет строки, ffill/bfill переносят соседнее значение,
# mean/zero/value заполняют пропуски. В main идут два прохода: cast → mean.
# Этот порядок превращает две ошибки x1 в NaN, затем заполняет все 12 пропусков.
def handle_missing(df: pd.DataFrame, col: str, action: str,
                   value=None) -> pd.DataFrame:
    """Обрабатывает пропуски в столбце col."""
    if col not in df.columns:
        raise KeyError(f"Столбец не найден: {col}")

    df = df.copy()

    if action == "drop":
        df = df.dropna(subset=[col])
    elif action == "cast":
        df[col] = pd.to_numeric(df[col], errors="coerce")
    elif action == "mean":
        # Pandas исключает NaN при расчёте среднего. Заполняем им только пропуски.
        df[col] = df[col].fillna(df[col].mean())
    elif action == "ffill":
        df[col] = df[col].ffill()
    elif action == "bfill":
        df[col] = df[col].bfill()
    elif action == "zero":
        df[col] = df[col].fillna(0)
    elif action == "value":
        if value is None:
            raise ValueError("Для action='value' нужно указать value")
        df[col] = df[col].fillna(value)
    else:
        raise ValueError(f"Неизвестное действие: {action}")

    return df


# Меню позволяет проверить данные, выбрать способ обработки столбца и закончить работу. main.py обрабатывает пропуски автоматически.
# В цикле меню можно вывести отчёт, обработать выбранный столбец или завершить работу.
# main.py выполняет очистку автоматически, этот цикл запускается отдельным вызовом.
def interactive_menu(df: pd.DataFrame) -> pd.DataFrame:
    """Интерактивное меню обработки пропусков."""
    while True:
        print("\n=== Меню обработки ===")
        print("1. Показать проблемы")
        print("2. Обработать столбец")
        print("3. Выход")
        # Меню повторно запрашивает действие, пока пользователь не выберет выход.
        choice = input("Выбор: ").strip()

        if choice == "1":
            print(check_data_quality(df))
        elif choice == "2":
            col = input("Столбец: ").strip()
            action = input(
                "Действие (drop/cast/mean/ffill/bfill/zero/value): "
            ).strip()
            val = input("Значение: ").strip() if action == "value" else None
            df = handle_missing(df, col, action, val)
            print("Готово.")
        elif choice == "3":
            break
        else:
            print("Неверный выбор.")

    return df


# NumPy удобен для вычислений по столбцам, матричных операций и создания тензоров.
# Получаем float64-массив (500, 6) без названий столбцов.
# Дальше x1 берём через data[:, 0], y — через data[:, -1].
def to_numpy(df: pd.DataFrame) -> np.ndarray:
    # Получаем числовую матрицу без названий столбцов.
    return df.to_numpy(dtype=np.float64)


# Доли 70/15/15 дают последовательные срезы на 350, 75 и 75 строк.
# Seed 42 в config нужен случайным операциям. Для случайного деления
# можно сначала взять np.random.default_rng(42).permutation(n).
def split_train_val_test(x: np.ndarray, ratios, percent: bool = False):
    """Разбивает массив на train/val/test.

    ratios: (r1, r2, r3). percent=True — в процентах.
    """
    r = np.array(ratios, dtype=float)
    if percent:
        r = r / 100.0
    r = r / r.sum()

    n = len(x)
    n_train = int(round(n * r[0]))
    n_val = int(round(n * r[1]))
    n_test = n - n_train - n_val

    # Последовательные срезы сохраняют порядок строк. Seed на такое разбиение не влияет.
    return x[:n_train], x[n_train:n_train + n_val], x[n_train + n_val:]