"""Rotinas numéricas para caracterização fractal."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResultadoFractal:
    dimensao: float
    r2: float
    log_inv_r: np.ndarray
    log_N: np.ndarray
    coeficientes: np.ndarray


def calcular_dimensao_box_counting(
    grade_binaria: np.ndarray,
) -> ResultadoFractal:
    """Estima a dimensão de similaridade por contagem de caixas."""
    if grade_binaria.ndim != 2 or grade_binaria.shape[0] != grade_binaria.shape[1]:
        raise ValueError("A grade binária deve ser quadrada e bidimensional.")

    tamanho = grade_binaria.shape[0]
    log_inv_r: list[float] = []
    contagens_N: list[int] = []

    for tamanho_caixa in (2, 4, 8, 16, 32, 64):
        if tamanho_caixa >= tamanho or tamanho % tamanho_caixa != 0:
            continue
        blocos = grade_binaria.reshape(
            tamanho // tamanho_caixa,
            tamanho_caixa,
            tamanho // tamanho_caixa,
            tamanho_caixa,
        ).swapaxes(1, 2)
        caixas_ocupadas = int(np.count_nonzero(np.any(blocos > 0, axis=(2, 3))))
        if caixas_ocupadas > 0:
            r = tamanho_caixa / tamanho
            log_inv_r.append(np.log(1.0 / r))
            contagens_N.append(caixas_ocupadas)

    if len(log_inv_r) < 2:
        raise ValueError("Não há escalas suficientes para ajuste linear.")

    x = np.asarray(log_inv_r)
    y = np.log(np.asarray(contagens_N))
    coeficientes = np.polyfit(x, y, 1)
    dimensao = float(coeficientes[0])
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return ResultadoFractal(dimensao, r2, x, y, coeficientes)
