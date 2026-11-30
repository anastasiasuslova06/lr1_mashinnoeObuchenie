"""Задания 23-26, 33, 46-49: производные, свёртка, нормы, матрицы."""

import numpy as np
from scipy.signal import convolve
from scipy import sparse


# gradient сохраняет длину ряда: внутри использует соседей с двух сторон, на краях — с одной. diff считает соседние разности.
# При шаге 1 в середине gradient берёт (x[i+1] − x[i−1])/2.
# На краях разность односторонняя. diff даёт n−1 разностей, gradient сохраняет n.
# Ниже axis=0 считает изменение вдоль строк отдельно для каждого столбца.
def derivative_1d(x: np.ndarray) -> np.ndarray:
    return np.gradient(x)


def gradient_2d(data: np.ndarray) -> np.ndarray:
    return np.gradient(data, axis=0)


# Свертка. full берёт все сдвиги, same — центральную часть, valid — только случаи полного перекрытия короткого ряда.
# Свёртка суммирует произведения при сдвигах с разворотом второго ряда.
# full — все сдвиги, same — центральная часть, valid — полное перекрытие.
# Для двух рядов по 500 элементов длины результата — 999, 500 и 1.
def convolution(x: np.ndarray, y: np.ndarray,
                mode: str = "full") -> np.ndarray:
    return np.convolve(x, y, mode=mode)


def convolution_scipy(x: np.ndarray, y: np.ndarray,
                      mode: str = "full") -> np.ndarray:
    return convolve(x, y, mode=mode)


def dot_product(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.dot(x, y))


def cross_product(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.cross(x[:3], y[:3])


def norm_l1(x: np.ndarray) -> float:
    return float(np.linalg.norm(x, ord=1))


def norm_l2(x: np.ndarray) -> float:
    return float(np.linalg.norm(x, ord=2))


# Каждое условие создаёт массив True/False. Границы −1 и 1 включаются в интервальную маску.
# Условия дают массивы True/False. sum() считает True.
# Для x1 получаем 253 положительных, 247 отрицательных, 0 нулей и 363 в [−1, 1].
def binary_masks(x: np.ndarray) -> dict:
    return {
        "positive": x > 0,
        "negative": x < 0,
        "zero": x == 0,
        "interval_[-1,1]": (x >= -1) & (x <= 1),
    }


# =====================================================================
# Задание 46
# =====================================================================
# Для 100 000 на 100 000 можно сгенерировать координаты ненулевых ячеек, собрать COO и перевести в CSR. Память CSR считаем по data, indices и indptr.
# Для 100 000×100 000 при density=1e−4 нужно 1 млн ненулевых ячеек.
# Уникальные линейные индексы можно разложить через divmod и собрать COO для перевода в CSR.
# CSR занимает data.nbytes + indices.nbytes + indptr.nbytes (около 12,4 МБ).
# Старый способ выбора индексов в sparse.random может выделять большой временный массив.
def sparse_matrix_demo(size: int = 10_000, density: float = 1e-4,
                       seed: int = 42):
    """Создаёт CSR-матрицу из случайных координат ненулевых элементов."""
    rng = np.random.default_rng(seed)
    count = round(size * size * density)
    positions = rng.choice(size * size, size=count, replace=False, shuffle=False)
    rows, columns = np.divmod(positions, size)
    values = rng.random(count)
    S = sparse.coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    print(f"[46] Разреженная матрица: shape = {S.shape}, nnz = {S.nnz}")
    return S


# =====================================================================
# Задание 47
# =====================================================================
# np.linalg.inv находит обратную матрицу. allclose проверяет, что M @ M_inv ≈ I.
# Для оценки устойчивости можно смотреть np.linalg.cond(M), порог det зависит от масштаба.
def inverse_matrix_demo(size: int = 100, seed: int = 42):
    rng = np.random.default_rng(seed)
    M = rng.random((size, size))
    det = np.linalg.det(M)
    print(f"\n[47] det(M) = {det:.4e}")
    if abs(det) > 1e-10:
        M_inv = np.linalg.inv(M)
        # Произведение матрицы и её обратной должно быть близко к единичной матрице.
        ok = np.allclose(M @ M_inv, np.eye(size), atol=1e-6)
        print(f"     M @ M_inv ≈ I: {ok}")
        return M, M_inv
    else:
        print("     Матрица вырождена")
        return M, None


# =====================================================================
# Задание 48
# =====================================================================
# Если включить четыре маски каждого столбца, их формы должны совпасть с X, а последняя ось вырастет с 3 до 7.
# По последней оси F хранятся исходные значения, MinMax и z-score.
# Если построить четыре маски над всей X и добавить их в stack, форма станет (500, 6, 7).
def build_F(X: np.ndarray):
    from src.scaling import MinMaxScalerCustom, StandardScalerCustom
    X_mm = MinMaxScalerCustom().fit_transform(X)
    X_std = StandardScalerCustom().fit_transform(X)
    # Последняя ось хранит три версии данных: исходную, MinMax и z-score. Маски строятся отдельно.
    F = np.stack([X, X_mm, X_std], axis=-1)
    print(f"\n[48] F.shape = {F.shape}")
    return F


# =====================================================================
# Задание 49
# =====================================================================
# PCA берёт шесть исходных признаков из F. Их масштабированные версии
# линейно связаны с исходными, поэтому в расчёт не входят.
# Пайплайн обучается на train для каждого числа компонент и оценивается на val.
# Поправка за масштабирование приводит log-likelihood к шкале исходных данных.
def pca_pipeline_demo(F: np.ndarray):
    import matplotlib.pyplot as plt
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from sklearn.decomposition import PCA

    from src.io_utils import save_figure
    from src.preprocess import split_train_val_test

    # Три слоя F описывают одни и те же признаки. Скалер обучаем на исходном слое.
    X_train, X_val, _ = split_train_val_test(F[..., 0], (70, 15, 15), percent=True)
    max_components = min(X_train.shape[0] - 1, X_train.shape[1] - 1)
    component_counts = range(1, max_components + 1)
    scalers = {"minmax": MinMaxScaler(), "std": StandardScaler()}
    results = {}
    fig, ax = plt.subplots()

    print("\n[49] Пайплайн scaler -> PCA:")
    for name, scaler in scalers.items():
        pipe = Pipeline([("scaler", scaler), ("pca", PCA(svd_solver="full"))])
        scores = []
        for k in component_counts:
            pipe.set_params(pca__n_components=k)
            pipe.fit(X_train)
            # Поправка за смену масштаба возвращает плотность в исходные единицы.
            log_jacobian = np.log(scaler.scale_).sum()
            if isinstance(scaler, StandardScaler):
                log_jacobian = -log_jacobian
            scores.append(pipe.score(X_val) + log_jacobian)

        best_index = int(np.argmax(scores))
        results[name] = scores[best_index]
        ax.plot(component_counts, scores, marker="o", label=name)
        print(f"     {name}: k={component_counts[best_index]}, "
              f"средний log-likelihood = {results[name]:.4f}")

    ax.set_xlabel("Число компонент")
    ax.set_ylabel("Средний log-likelihood на валидации")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, "task49_pca_loglik")
    plt.close(fig)

    best = max(results, key=results.get)
    print(f"     Лучший вариант: {best}")
    return results


# =====================================================================
# Запуск заданий 46-49
# =====================================================================
def run_tasks_46_49(data: np.ndarray) -> None:
    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 46-49. Матричные операции и пайплайн")
    print("=" * 60)

    sparse_matrix_demo()
    inverse_matrix_demo()
    F = build_F(data)
    pca_pipeline_demo(F)

    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 46-49 ВЫПОЛНЕНЫ")
    print("=" * 60)