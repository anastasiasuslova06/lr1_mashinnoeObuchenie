"""Задания 1-3, 5: чтение, запись, сохранение изображений, вывод таблицы."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat, savemat

from src.config import timestamped_filename


# Pandas читает листы Excel и текстовые таблицы, а scipy.io загружает именованные массивы MATLAB.
# XLSX — листы Excel (Pandas/openpyxl), CSV и TXT — текст с разделителем.
# MAT — именованные массивы MATLAB (scipy.io). Здесь MAT-чтение берёт первый массив.
# Экспорт TXT ниже использует табуляцию. Для чтения своего экспорта нужен sep="\t",
# иначе r"\s+" разделит пробел внутри timestamp.
def read_table(path: str) -> pd.DataFrame:
    """Универсальное чтение табличных данных."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".xlsx":
        df = pd.read_excel(p)
    # Здесь первая строка CSV считается заголовком. Для файла без заголовка при чтении задают header=None.
    elif ext == ".csv":
        df = pd.read_csv(p)
    elif ext == ".txt":
        df = pd.read_csv(p, sep=r"\s+", engine="python")
    elif ext == ".mat":
        mat = loadmat(p)
        arrays = {k: v for k, v in mat.items() if not k.startswith("__")}
        key = next(iter(arrays))
        df = pd.DataFrame(arrays[key])
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext}")

    # Переименовываем столбцы с целочисленными именами. Для CSV без заголовка при чтении потребуется header=None.
    # Для файлов без заголовка при чтении нужен header=None.
    # Тогда первая строка сохранится как данные, а числовые метки станут col_0, col_1, …
    if all(isinstance(c, int) for c in df.columns):
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    return df


# При записи Excel используем openpyxl, в TXT разделяем поля табуляцией, а в MAT сохраняем массив и имена столбцов.
def write_table(df: pd.DataFrame, base_name: str) -> dict:
    """Сохраняет DataFrame во все форматы с timestamp в имени."""
    paths = {}

    paths["xlsx"] = timestamped_filename(base_name, "xlsx")
    df.to_excel(paths["xlsx"], index=False, engine="openpyxl")

    paths["csv"] = timestamped_filename(base_name, "csv")
    df.to_csv(paths["csv"], index=False)

    paths["txt"] = timestamped_filename(base_name, "txt")
    df.to_csv(paths["txt"], sep="\t", index=False)

    paths["mat"] = timestamped_filename(base_name, "mat")
    savemat(paths["mat"], {
        "data": df.to_numpy(),
        "columns": np.array(df.columns, dtype=object),
    })

    return paths


# Имя output/<имя>_<дата_время>.png строится в config.timestamped_filename.
# dpi=150 задаёт разрешение, bbox_inches="tight" сокращает поля вокруг рисунка.
def save_figure(fig, base_name: str) -> str:
    """Сохраняет matplotlib-фигуру в PNG."""
    path = timestamped_filename(base_name, "png")
    # Расширение задаёт формат PNG, dpi — разрешение, а tight сокращает поля вокруг рисунка.
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def show_table(df: pd.DataFrame, n: int = 10) -> None:
    """Выводит первые n строк, размерность и типы столбцов."""
    print(df.head(n))
    print(f"\nShape: {df.shape}")
    print(f"Dtypes:\n{df.dtypes}")