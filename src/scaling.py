"""Задания 10, 11, 34: MinMax, Standard, сравнение со sklearn."""

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# Храним минимум, максимум и границы [a, b] для обратного преобразования. При [0, 1] достаточно поделить сдвинутое значение на размах.
# u = (x − min) / (max − min), z = a + u·(b − a).
# Для восстановления x нужно снять сдвиг a, поделить на b − a, вернуть размах и min.
# Границы a, b и рассчитанные по столбцам min_, max_ хранятся в объекте.
class MinMaxScalerCustom:
    """Min-Max масштабирование в диапазон [a, b]."""

    def __init__(self, a: float = 0.0, b: float = 1.0):
        self.a, self.b = a, b
        self.min_, self.max_ = None, None

    def fit(self, x: np.ndarray):
        # axis=0 означает, что минимум и максимум вычисляются отдельно для каждого столбца.
        self.min_ = np.min(x, axis=0)
        self.max_ = np.max(x, axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        denom = np.where(self.max_ - self.min_ == 0,
                         1, self.max_ - self.min_)
        # Сначала переносим значения в диапазон [0, 1], потом растягиваем и сдвигаем его до [a, b].
        return self.a + (x - self.min_) * (self.b - self.a) / denom

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, x_new: np.ndarray) -> np.ndarray:
        denom = np.where(self.max_ - self.min_ == 0,
                         1, self.max_ - self.min_)
        # Отменяем сдвиг и растяжение, используя сохранённые минимум и максимум.
        return (x_new - self.a) * denom / (self.b - self.a) + self.min_


# Стандартизация измеряет отклонение от среднего в единицах СКО. При ddof=1 в формуле дисперсии делят на n−1, при ddof=0 — на n.
# z = (x − среднее) / СКО, обратно x = z·СКО + среднее.
# ddof=0 делит сумму квадратов на n, ddof=1 — на n−1 (поправка для дисперсии).
# Наш класс и StandardScaler используют ddof=0.
class StandardScalerCustom:
    """Стандартизация: (x - mean) / std (ddof=0)."""

    def __init__(self):
        self.mean_, self.std_ = None, None

    def fit(self, x: np.ndarray):
        self.mean_ = np.mean(x, axis=0)
        # ddof=0 означает деление на число наблюдений при расчёте дисперсии. Так же делает StandardScaler.
        self.std_ = np.std(x, axis=0, ddof=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        std = np.where(self.std_ == 0, 1, self.std_)
        # Вычитаем среднее и делим на СКО. Для константного столбца используем 1 в знаменателе.
        return (x - self.mean_) / std

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, x_new: np.ndarray) -> np.ndarray:
        std = np.where(self.std_ == 0, 1, self.std_)
        # Возвращаем значения в исходную шкалу: умножаем на СКО и прибавляем среднее.
        return x_new * std + self.mean_


# Одинаковые входы позволяют сравнить преобразования через allclose с допуском на округление.
# На одном входе сравниваем transform через allclose с допуском.
# Обратимость проверяем сравнением inverse_transform(transform(x)) с x.
# Здесь прямые преобразования сверены для обоих скалеров, обратное — для MinMax.
def compare_with_sklearn(x: np.ndarray) -> None:
    custom_mm = MinMaxScalerCustom().fit(x)
    sk_mm = MinMaxScaler().fit(x)
    assert np.allclose(custom_mm.transform(x), sk_mm.transform(x), atol=1e-10)

    custom_std = StandardScalerCustom().fit(x)
    sk_std = StandardScaler().fit(x)
    assert np.allclose(custom_std.transform(x), sk_std.transform(x), atol=1e-10)

    # Проверяем, можно ли восстановить исходные числа после MinMax с учётом округления.
    x_back = custom_mm.inverse_transform(custom_mm.transform(x))
    assert np.allclose(x, x_back, atol=1e-10)
    print("Сравнение с sklearn: OK")