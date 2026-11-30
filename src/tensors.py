"""Задания 38-45: тензорные вычисления (TensorFlow, PyTorch, Keras)."""

import numpy as np
import tensorflow as tf
import torch
import keras
from keras import ops


# Тензор хранит многомерные данные, как ndarray, и в библиотеке может участвовать в расчётах на GPU и вычислении градиентов.
# tf.constant и torch.tensor переводят NumPy (500, 6) в float32.
# Тензорные библиотеки поддерживают GPU и автоматическое вычисление градиентов.
def make_tf_tensor(data: np.ndarray) -> tf.Tensor:
    # Создаём тензор TensorFlow той же формы и переводим числа в float32.
    return tf.constant(data, dtype=tf.float32)


def make_pt_tensor(data: np.ndarray) -> torch.Tensor:
    # Создаём тензор PyTorch той же формы и переводим числа в float32.
    return torch.tensor(data, dtype=torch.float32)


def make_random_tensors(n: int, m: int, k: int = 5, p: int = 4):
    A = tf.random.uniform((k, n), minval=0, maxval=10, dtype=tf.int32)
    W = tf.random.normal((m, p))
    B = tf.random.uniform((k, p))
    return A, W, B


# В соседних матрицах для умножения должны совпасть внутренние размеры. Форма B совпадает с формой результата.
# A(5, 500) @ X(500, 6) @ W(6, 4) + B(5, 4) → (5, 4).
# Внутренние размеры каждой пары совпадают. В TF приводим A к float32.
# В PyTorch ниже случайные A, W, B генерируются отдельно, формы те же.
def tf_axw_plus_b(X_tf: tf.Tensor, A: tf.Tensor,
                  W: tf.Tensor, B: tf.Tensor) -> tf.Tensor:
    # Формы: (5×500) @ (500×6) дают (5×6), затем умножение на W даёт (5×4).
    AX = tf.matmul(tf.cast(A, tf.float32), X_tf)
    AXW = tf.matmul(AX, W)
    return AXW + B


def pt_axw_plus_b(X_pt: torch.Tensor, n: int, m: int,
                  k: int = 5, p: int = 4) -> torch.Tensor:
    A = torch.randint(0, 10, (k, n), dtype=torch.float32)
    W = torch.randn(m, p)
    B = torch.rand(k, p)
    # Прибавляем B формы (5×4) поэлементно к результату матричных умножений.
    return A @ X_pt @ W + B


def make_T_P_Q(shape=(3, 10)) -> tuple:
    T = np.random.rand(*shape)
    P = np.random.rand(*shape)
    # Значения Q неотрицательны, чтобы квадратный корень был действительным.
    Q = np.random.rand(*shape)
    return T, P, Q


# sin, exp, sqrt, умножение и abs действуют поэлементно на матрицах (3, 10).
# Для вещественного sqrt достаточно Q ≥ 0. Ноль допустим.
def keras_operation(T: np.ndarray, P: np.ndarray, Q: np.ndarray):
    T_k = ops.convert_to_tensor(T)
    P_k = ops.convert_to_tensor(P)
    Q_k = ops.convert_to_tensor(Q)
    # sin, exp, sqrt, умножение и модуль применяются отдельно к каждой ячейке.
    return ops.abs(ops.sin(T_k) - ops.exp(P_k) * ops.sqrt(Q_k))


def torch_operation(T: np.ndarray, P: np.ndarray, Q: np.ndarray):
    T_t = torch.tensor(T)
    P_t = torch.tensor(P)
    Q_t = torch.tensor(Q)
    return torch.abs(torch.sin(T_t) - torch.exp(P_t) * torch.sqrt(Q_t))


def run_tasks_38_45(data: np.ndarray) -> None:
    n, m = data.shape
    k, p = 5, 4

    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 38-45. Тензорные вычисления")
    print("=" * 60)

    X_tf = make_tf_tensor(data)
    print(f"\n[38] TensorFlow-тензор: shape = {tuple(X_tf.shape)}, "
          f"dtype = {X_tf.dtype}")

    X_pt = make_pt_tensor(data)
    print(f"[39] PyTorch-тензор: shape = {tuple(X_pt.shape)}, "
          f"dtype = {X_pt.dtype}")

    A, W, B = make_random_tensors(n, m, k, p)
    print(f"\n[40] Случайные тензоры: A{A.shape}, W{W.shape}, B{B.shape}")

    result_tf = tf_axw_plus_b(X_tf, A, W, B)
    print(f"[41] TF: A @ X @ W + B -> shape = {tuple(result_tf.shape)}")

    result_pt = pt_axw_plus_b(X_pt, n, m, k, p)
    print(f"[42] PyTorch: A @ X @ W + B -> shape = {tuple(result_pt.shape)}")

    T, P, Q = make_T_P_Q()
    print(f"\n[43] Матрицы T{T.shape}, P{P.shape}, Q{Q.shape}")

    V_k = keras_operation(T, P, Q)
    print(f"[44] Keras: |sin(T) - exp(P)*sqrt(Q)| -> shape = {tuple(V_k.shape)}")

    V_t = torch_operation(T, P, Q)
    print(f"[45] PyTorch: та же операция -> shape = {tuple(V_t.shape)}")

    print("\n" + "=" * 60)
    print("ЗАДАНИЯ 38-45 ВЫПОЛНЕНЫ")
    print("=" * 60)