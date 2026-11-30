"""main.py — точка входа лабораторной работы №1.

Вариант 12. Столбцы: x1, x2, x3, x4, x5, y.
Задания 1-13: чтение/запись, предобработка.
Задания 14-37: статистический анализ, матричные операции,
               скользящее окно.
Задания 38-49: тензоры, матричные операции, пайплайн.
Задание 50: обработка изображения при наличии файла data/image.jpg.
"""

from src.config import set_seeds
set_seeds(42)

import os
import numpy as np
import pandas as pd

from src.io_utils import read_table, write_table, show_table
from src.data_loader import check_data_quality, extract_columns, cast_types
from src.preprocess import handle_missing, to_numpy, split_train_val_test
from src.scaling import (MinMaxScalerCustom, StandardScalerCustom,
                         compare_with_sklearn)

from src import stats_analysis as sa
from src import matrix_ops as mo
from src import windows as win
from src import tensors as tn


# ============================================================
# Вариант 12: столбцы x1, x2, x3, x4, x5, y
# ============================================================
VARIANT_COLS = ["x1", "x2", "x3", "x4", "x5", "y"]
DATA_PATH = "data/dataset_var12.csv"


def main():
    # ============================================================
    # РАЗДЕЛ 1. Чтение и запись данных
    # ============================================================
    print("=" * 60)
    print("РАЗДЕЛ 1. Чтение и запись")
    print("=" * 60)

    df = read_table(DATA_PATH)
    print(f"Загружено: {df.shape}")

    print("\n[5] Первые 5 строк:")
    show_table(df, n=5)

    print("\n[4] Отчёт о качестве данных:")
    report = check_data_quality(df)
    for k, v in report.items():
        print(f"  {k}: {v}")

    print("\n[2] Сохранение во все форматы:")
    # Сохраняем загруженную таблицу. Очистка начинается позже и выполняется на отдельной копии.
    # Несмотря на имя dataset_processed, здесь сохраняем исходные 500×9.
    # Очистка и выбор шести столбцов идут ниже.
    paths = write_table(df, "dataset_processed")
    for fmt, p in paths.items():
        print(f"  {fmt}: {p}")

    # ============================================================
    # РАЗДЕЛ 2. Предобработка
    # ============================================================
    print("\n" + "=" * 60)
    print("РАЗДЕЛ 2. Предобработка")
    print("=" * 60)

    print(f"\n[6] Извлечение столбцов: {VARIANT_COLS}")
    df_subset = extract_columns(df, VARIANT_COLS)
    print(f"    shape = {df_subset.shape}")

    # --- Задание 8: обработка "ошибка" и пропусков ---
    print("\n[8] Обработка некорректных значений и пропусков:")
    # На первом проходе строки вроде «ошибка» превращаются в NaN.
    for c in VARIANT_COLS:
        df_subset = handle_missing(df_subset, c, "cast")   # "ошибка" → NaN
    print("    NaN после cast:")
    print(df_subset.isna().sum())

    # На втором проходе каждый пропуск заменяется средним своего столбца.
    for c in VARIANT_COLS:
        df_subset = handle_missing(df_subset, c, "mean")   # NaN → среднее
    print("    NaN после fill mean:")
    print(df_subset.isna().sum())

    # --- Задание 7: явные типы ---
    type_map = {c: "float64" for c in VARIANT_COLS}
    df_typed = cast_types(df_subset, type_map)
    print("\n[7] Типы после cast_types:")
    print(df_typed.dtypes)

    # --- Задание 9: DataFrame → NumPy ---
    data = to_numpy(df_typed)
    print(f"\n[9] data.shape = {data.shape}")

    # --- Задание 12: разбиение на 3 части ---
    # Делим строки по порядку: 350 для обучения, 75 для проверки настроек и 75 для теста.
    xtr, xval, xte = split_train_val_test(data, (70, 15, 15), percent=True)
    print(f"\n[12] train: {xtr.shape}, val: {xval.shape}, test: {xte.shape}")

    # ============================================================
    # РАЗДЕЛ 3. Задания 14-37
    # ============================================================
    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 14-37")
    print("=" * 60)

    # Двоеточие выбирает все строки, а 0 — первый столбец x1.
    x = data[:, 0]    # x1
    y = data[:, -1]   # y

    # --- 14 ---
    print("\n[14] График исходных данных...")
    sa.plot_series(data, "Исходные данные (вариант 12)")

    # --- 15 ---
    print("[15] Гистограмма...")
    sa.plot_histogram(x, bins=30, name="task15_hist_x1")

    # --- 16 ---
    print("[16] Отсортированные столбцы:")
    sa.show_sorted(df_typed)

    # --- 17 ---
    print("[17] ECDF...")
    sa.plot_ecdf(x, name="task17_ecdf_x1")

    # --- 18 ---
    print("\n[18] Статистики по x1:")
    for k, v in sa.column_stats(x).items():
        print(f"  {k}: {v:.4f}")
    print("\n[18] Пандас-статистики:")
    sa.pandas_stats(df_typed)

    # --- 19 ---
    print("\n[19] Доверительные интервалы (alpha=0.05):")
    print("  CI mean:", sa.ci_mean(x))
    print("  CI var :", sa.ci_var(x))

    # --- 20 ---
    print("\n[20] Ковариация и корреляция:")
    cov, corr = sa.covariance_correlation(data)
    print("  Cov:\n", cov)
    print("  Corr:\n", corr)

    # --- 21 ---
    print("\n[21] Значимость корреляции x1 vs y:")
    sa.correlation_significance(x, y)

    # --- 22 ---
    print("[22] Взаимная корреляция...")
    sa.plot_cross_correlation(x, y, max_lags=50)

    # --- 23 ---
    print("\n[23] Производная и градиент:")
    print("  производная x1 (первые 5):", mo.derivative_1d(x)[:5])
    print("  градиент data shape:", mo.gradient_2d(data).shape)

    # --- 24 ---
    print("\n[24] Свёртка:")
    conv_np = mo.convolution(x, y)
    # NumPy и SciPy считают полную свёртку. allclose учитывает погрешность округления.
    conv_sp = mo.convolution_scipy(x, y)
    print("  len:", len(conv_np),
          "| совпадает с scipy:", np.allclose(conv_np, conv_sp))

    # --- 25 ---
    # np.dot(x, y) даёт одно число — сумму произведений по всем строкам.
    # np.cross(x[:3], y[:3]) даёт нормаль к двум 3D-векторам.
    print("\n[25] Скалярное и векторное произведения:")
    print("  dot(x1, y)            =", mo.dot_product(x, y))
    print("  cross(x1[:3], y[:3])  =", mo.cross_product(x[:3], y[:3]))

    # --- 26 ---
    print("\n[26] Нормы:")
    # L1 = сумма модулей (374,03), L2 = корень из суммы квадратов (18,73).
    print("  ||x1||_1 =", mo.norm_l1(x))
    print("  ||x1||_2 =", mo.norm_l2(x))

    # --- 27 ---
    print("\n[27] Проверка гипотез о распределении:")
    sa.test_distribution(x, dist="norm")
    sa.test_distribution(x, dist="uniform")
    sa.shapiro_test(x)

    # --- 28-30 ---
    print("\n[28] Спектрограмма...")
    sa.plot_spectrogram(x, fs=1.0)
    print("[29] Периодограмма...")
    sa.plot_periodogram(x, fs=1.0)
    print("[30] АЧХ через FFT...")
    sa.plot_fft_amplitude(x)

    # --- 31-32 ---
    print("[31] Кубическая интерполяция...")
    sa.plot_cubic_interpolation(x, factor=10)
    print("[32] Интерполяция сплайнами...")
    sa.plot_spline_interpolation(x, factor=10)

    # --- 33 ---
    print("\n[33] Бинарные маски:")
    for name, m in mo.binary_masks(x).items():
        print(f"  {name}: {m.sum()} элементов")

    # --- 34 ---
    print("\n[34] Сравнение со sklearn:")
    compare_with_sklearn(data[:, [0]])

    # --- 36-37 ---
    print("\n[36-37] Скользящее окно и среднее:")
    w = win.sliding_window(x, width=5)
    ma = win.moving_average(x, width=5)
    print("  sliding_window shape:", w.shape)
    print("  moving_average (первые 5):", ma[:5])

    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 14-37 ВЫПОЛНЕНЫ. Графики сохранены в output/")
    print("=" * 60)

    # ============================================================
    # ЗАДАНИЯ 38-45. Тензоры
    # ============================================================
    tn.run_tasks_38_45(data)

    # ============================================================
    # ЗАДАНИЯ 46-49. Матричные операции и пайплайн
    # ============================================================
    mo.run_tasks_46_49(data)

    # ============================================================
    # ЗАДАНИЕ 50. Обработка изображения
    # ============================================================
    img_path = "data/image.jpg"
    if os.path.exists(img_path):
        from src import image_proc as ip
        ip.run_task50(img_path)
    else:
        print(f"\n[50] Пропущено: {img_path} не найден "
              f"(положи любое цветное изображение в data/image.jpg)")

    print("\n" + "=" * 60)
    print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
    print("=" * 60)


if __name__ == "__main__":
    main()