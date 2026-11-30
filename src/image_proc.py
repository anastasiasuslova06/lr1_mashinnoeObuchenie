"""Задание 50. Обработка изображения средствами SciPy."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate, gaussian_filter
from sklearn.decomposition import PCA

from src.io_utils import save_figure


def split_channels(img: np.ndarray) -> dict:
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError("Ожидается цветное изображение (H, W, 3)")

    # Последняя ось содержит цветовые каналы: 0 — красный, 1 — зелёный, 2 — синий.
    r = img[..., 0].copy()
    g = img[..., 1].copy()
    b = img[..., 2].copy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(img);              axes[0].set_title("Исходное")
    axes[1].imshow(r, cmap="Reds");   axes[1].set_title("Красный канал")
    axes[2].imshow(g, cmap="Greens"); axes[2].set_title("Зелёный канал")
    axes[3].imshow(b, cmap="Blues");  axes[3].set_title("Синий канал")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_channels")
    plt.close(fig)
    return {"r": r, "g": g, "b": b}


def rotate_image(img: np.ndarray, angle: float = 40.0) -> np.ndarray:
    # Кубическая интерполяция оценивает цвета между пикселями. reshape=True сохраняет всё повёрнутое изображение.
    rotated = rotate(
        img.astype(np.float32),
        angle=angle,
        reshape=True,
        order=3,
        mode="constant",
    )
    rotated = np.clip(rotated, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);     axes[0].set_title("Исходное")
    axes[1].imshow(rotated); axes[1].set_title(f"Поворот на {angle}°")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_rotated")
    plt.close(fig)
    return rotated


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8)
    # Считаем яркость как взвешенную сумму каналов. Наибольший вес у зелёного.
    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);                  axes[0].set_title("Исходное")
    axes[1].imshow(gray_u8, cmap="gray"); axes[1].set_title("Ч/Б")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_gray")
    plt.close(fig)
    return gray_u8


def gray_histogram(gray: np.ndarray, bins: int = 256) -> dict:
    # Сначала превращаем изображение в ряд яркостей, затем считаем пиксели в каждом интервале.
    hist, bin_edges = np.histogram(gray.ravel(), bins=bins, range=(0, 255))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(bin_edges[:-1], hist, width=1, color="black", align="edge")
    ax.set_title("Гистограмма ч/б изображения")
    ax.set_xlabel("Яркость")
    ax.set_ylabel("Частота")
    ax.set_xlim(0, 255)
    save_figure(fig, "task50_gray_hist")
    plt.close(fig)
    return {"hist": hist, "bin_edges": bin_edges}


def split_by_histogram(gray: np.ndarray, hist_info: dict) -> tuple:
    hist = hist_info["hist"]
    edges = hist_info["bin_edges"]
    cum = np.cumsum(hist)
    total = cum[-1]

    # Находим пороги, где накопленное число пикселей достигает примерно 33% и 66%.
    t1 = edges[np.searchsorted(cum, total * 0.33)]
    t2 = edges[np.searchsorted(cum, total * 0.66)]

    part1 = np.where(gray <= t1, gray, 0).astype(np.uint8)
    part2 = np.where((gray > t1) & (gray <= t2), gray, 0).astype(np.uint8)
    part3 = np.where(gray > t2, gray, 0).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(part1, cmap="gray"); axes[0].set_title(f"Тёмные (≤ {t1:.0f})")
    axes[1].imshow(part2, cmap="gray"); axes[1].set_title(f"Средние ({t1:.0f}-{t2:.0f})")
    axes[2].imshow(part3, cmap="gray"); axes[2].set_title(f"Светлые (> {t2:.0f})")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_split3")
    plt.close(fig)
    return part1, part2, part3


# Центр — (w/2, h/2), R = min(h, w)/2 − 2.
# Квадрат расстояния > R² отмечает внешние пиксели. Обнуляем их во всех каналах.
def add_circular_frame(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    cy, cx = h / 2.0, w / 2.0
    R = min(h, w) / 2.0 - 2

    Y, X = np.ogrid[:h, :w]
    # Проверяем квадрат расстояния до центра. Всё за пределами круга ниже закрашиваем чёрным.
    mask_outside = (X - cx) ** 2 + (Y - cy) ** 2 > R ** 2

    framed = img.copy()
    if framed.ndim == 2:
        framed[mask_outside] = 0
    else:
        framed[mask_outside, :] = 0

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);    axes[0].set_title("Исходное")
    axes[1].imshow(framed); axes[1].set_title("В круговой рамке")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_framed")
    plt.close(fig)
    return framed


# Прибавляем N(0, 25²) в единицах яркости, затем clip до [0, 255].
# В gaussian_blur ниже sigma=2 задаётся в пикселях, RGB-каналы фильтруются отдельно.
def add_noise(img: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    # Генерируем случайную поправку для каждой яркости. После сложения ограничиваем значения диапазоном 0–255.
    noise = np.random.normal(0.0, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);   axes[0].set_title("Исходное")
    axes[1].imshow(noisy); axes[1].set_title(f"Шум (σ = {sigma})")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_noisy")
    plt.close(fig)
    return noisy


# Размытие усредняет соседние пиксели. Для RGB обрабатываем каждый канал отдельно.
# У гауссова фильтра ближайшие пиксели имеют больший вес. Увеличение sigma усиливает размытие.
def gaussian_blur(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if img.ndim == 3:
        blurred = np.stack(
            [gaussian_filter(img[..., c].astype(np.float32), sigma=sigma)
             for c in range(img.shape[2])],
            axis=-1,
        )
    else:
        blurred = gaussian_filter(img.astype(np.float32), sigma=sigma)
    blurred = np.clip(blurred, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);     axes[0].set_title("Исходное")
    axes[1].imshow(blurred); axes[1].set_title(f"Размытие (σ = {sigma})")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_blurred")
    plt.close(fig)
    return blurred


# В unsharp masking sigma задаёт масштаб выделяемых деталей, а amount — силу их усиления.
# Результат = исходное + amount·(исходное − размытое).
# sigma=2 задаёт масштаб деталей, amount=1.5 — силу усиления.
def sharpen_image(img: np.ndarray, sigma: float = 2.0,
                  amount: float = 1.5) -> np.ndarray:
    if img.ndim == 3:
        blurred = np.stack(
            [gaussian_filter(img[..., c].astype(np.float32), sigma=sigma)
             for c in range(img.shape[2])],
            axis=-1,
        )
    else:
        blurred = gaussian_filter(img.astype(np.float32), sigma=sigma)

    # Из оригинала вычитаем размытую копию, чтобы выделить детали, и добавляем эту разность с усилением.
    sharpened = img.astype(np.float32) + amount * (img.astype(np.float32) - blurred)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img);       axes[0].set_title("Исходное")
    axes[1].imshow(sharpened); axes[1].set_title(f"Sharpening (amount={amount})")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_sharpened")
    plt.close(fig)
    return sharpened


# При 1024×1024 уже больше миллиона пикселей. Чем их больше, тем больше временные массивы и время повторного расчёта PCA.
# Строки PCA — пиксели, столбцы — RGB. Прямое преобразование сжимает
# три канала до k координат, обратное восстанавливает RGB. MSE считаем до uint8.
# Для этого изображения MSE около 324,0 при k=1, 116,6 при k=2 и почти 0 при k=3.
# Размер 1024×1024 служит ориентиром по памяти и времени. Один массив RGB 1920×1080
# в float32 занимает около 25 МБ. Копии и повторные fit увеличивают затраты.
def apply_pca_to_image(img: np.ndarray, n_components: int = 3) -> dict:
    """PCA к изображению.

    Для цветного (H, W, 3) max компонент = 3, для ч/б (H, W) = 1.
    """
    h, w = img.shape[:2]

    if img.ndim == 3:
        # Для PCA строка — один пиксель, а три столбца — значения R, G и B.
        flat = img.reshape(-1, img.shape[2]).astype(np.float32)
        features_per_pixel = img.shape[2]
    else:
        flat = img.reshape(-1, 1).astype(np.float32)
        features_per_pixel = 1

    # Максимум компонент = min(n_samples, n_features, n_components)
    max_k = min(flat.shape[0], flat.shape[1], n_components)

    pca = PCA(n_components=max_k)
    transformed = pca.fit_transform(flat)
    restored = pca.inverse_transform(transformed)

    restored_img = restored.reshape(h, w, features_per_pixel).astype(np.float32)
    restored_img = np.clip(restored_img, 0, 255).astype(np.uint8)
    if features_per_pixel == 1:
        restored_img = restored_img[..., 0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img, cmap="gray" if img.ndim == 2 else None)
    axes[0].set_title("Исходное")
    axes[1].imshow(restored_img, cmap="gray" if img.ndim == 2 else None)
    axes[1].set_title(f"PCA ({pca.n_components_}) компонент")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "task50_pca_restored")
    plt.close(fig)

    # MSE от 1 до max_k
    mse_values = []
    for k in range(1, max_k + 1):
        pca_k = PCA(n_components=k)
        t = pca_k.fit_transform(flat)
        r = pca_k.inverse_transform(t)
        # Сравниваем исходные и восстановленные цвета до округления в uint8.
        mse_values.append(float(np.mean((flat - r) ** 2)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, max_k + 1), mse_values, marker="o")
    ax.set_xlabel("Число компонент")
    ax.set_ylabel("MSE")
    ax.set_title("MSE vs число компонент PCA")
    ax.grid(True, alpha=0.3)
    save_figure(fig, "task50_pca_mse")
    plt.close(fig)

    return {
        "restored": restored_img,
        "mse_curve": mse_values,
        "components": pca.components_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
    }

# Поворот и гауссов фильтр выполняет SciPy, PCA — sklearn, каналы и маски обрабатываются через NumPy.
# Для анализа яркости строим гистограмму серого изображения и делим его по порогам.
# Каналы, поворот, круглая маска, шум, размытие, резкость и PCA используют исходное RGB.
# Поворот и фильтры — scipy.ndimage, PCA — sklearn, остальное — NumPy и Matplotlib.
def run_task50(image_path: str) -> dict:
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 50. Обработка изображения")
    print("=" * 60)

    img = plt.imread(image_path)
    if img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    results = {}
    print("[50.1] Разделение каналов...")
    results["channels"] = split_channels(img)
    print("[50.2] Поворот на 40°...")
    results["rotated"] = rotate_image(img, angle=40.0)
    print("[50.3] Ч/Б...")
    results["gray"] = to_grayscale(img)
    print("[50.4] Гистограмма...")
    results["hist"] = gray_histogram(results["gray"])
    print("[50.5] Разбиение на 3 части...")
    results["parts"] = split_by_histogram(results["gray"], results["hist"])
    print("[50.6] Круговая рамка...")
    results["framed"] = add_circular_frame(img)
    print("[50.7] Шум...")
    results["noisy"] = add_noise(img, sigma=25.0)
    print("[50.8] Размытие...")
    results["blurred"] = gaussian_blur(img, sigma=2.0)
    print("[50.9] Sharpening...")
    results["sharpened"] = sharpen_image(img, sigma=2.0, amount=1.5)
    print("[50.10] PCA...")
    results["pca"] = apply_pca_to_image(img, n_components=3)

    print("\nЗадание 50 выполнено. Графики сохранены в output/.")
    return results