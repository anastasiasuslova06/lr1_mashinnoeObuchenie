"""Задания 4, 6, 7: проверка качества, извлечение, типы."""

import numpy as np
import pandas as pd


# Пропуски считаем через isna, типы смотрим через dtypes. Проверка преобразования отдельно выявляет некорректный текст.
# isna().sum() считает пропуски, dtypes показывает типы. Маска ниже
# отделяет непустые значения, которые не стали числами, от исходных NaN.
# В CSV 10 пропусков x2 и 2 строки «ошибка» в x1. При dtype str проверка object
# пропускает x1, поэтому эти две ошибки видны после to_numeric в предобработке.
def check_data_quality(df: pd.DataFrame) -> dict:
    """Проверяет пустые ячейки, некорректные данные, типы."""
    report = {
        "missing": df.isna().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "non_numeric": {},
    }
    for col in df.columns:
        if df[col].dtype == object:
            # После преобразования в NaN попадут и прежние пропуски, и строки, которые нельзя прочитать как числа.
            converted = pd.to_numeric(df[col], errors="coerce")
            bad_mask = converted.isna() & df[col].notna()
            if bad_mask.any():
                report["non_numeric"][col] = df.loc[bad_mask, col].head(5).tolist()
    return report


# Копия выбранных столбцов позволяет менять рабочую таблицу независимо от исходной.
# Вариант 12 берёт x1–x5 и y. .copy() даёт отдельную таблицу 500×6
# для очистки. Исходный CSV меняется только при явной записи в него.
def extract_columns(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Возвращает новый DataFrame с нужными столбцами."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Нет столбцов: {missing}")
    return df[cols].copy()


# astype задаёт конкретный тип. В отличие от to_numeric с errors='coerce', неподходящее значение вызывает исключение.
# astype задаёт точный тип float64 и выдаст ошибку для текста «ошибка».
# to_numeric(errors="coerce") превращает такой текст в NaN. Его вызываем раньше.
def cast_types(df: pd.DataFrame, type_map: dict) -> pd.DataFrame:
    """type_map: {'col': 'float64', ...}"""
    df = df.copy()
    for col, dtype in type_map.items():
        if col not in df.columns:
            raise KeyError(f"Столбец не найден: {col}")
        df[col] = df[col].astype(dtype)
    return df