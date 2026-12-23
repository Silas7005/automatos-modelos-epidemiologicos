"""Interface de linha de comando da simulação."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from .analysis import calcular_dimensao_box_counting
from .model import (
    INFECTADO,
    EpidemiaAutomatoCelular,
    ParametrosSIRS,
    resolver_edo_sirs,
)
from .plots import configurar_matematica, salvar_figuras


def criar_argumentos() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulação SIRS em autômato celular 2D."
    )
    parser.add_argument("--tamanho", type=int, default=128)
    parser.add_argument("--passos", type=int, default=250)
    parser.add_argument("--beta", type=float, default=0.42)
    parser.add_argument("--gamma", type=float, default=0.10)
    parser.add_argument("--mu", type=float, default=0.005)
    parser.add_argument("--omega", type=float, default=0.015)
    parser.add_argument("--p-inicial", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("resultados/figuras"),
        help="Diretório onde as figuras serão gravadas.",
    )
    return parser


def main() -> None:
    args = criar_argumentos().parse_args()
    parametros = ParametrosSIRS(
        tamanho=args.tamanho,
        beta=args.beta,
        gamma=args.gamma,
        mu=args.mu,
        omega=args.omega,
        p_inf_inicial=args.p_inicial,
        seed=args.seed,
    )

    matplotlib.use("Agg")
    configurar_matematica()
    simulacao = EpidemiaAutomatoCelular(parametros)
    simulacao.executar(passos=args.passos)
    edo = resolver_edo_sirs(
        args.passos,
        simulacao.historico_S[0],
        simulacao.historico_I[0],
        simulacao.historico_R[0],
        parametros.beta,
        parametros.gamma,
        parametros.mu,
        parametros.omega,
    )

    tempos = (25, 220)
    resultados = []
    for tempo in tempos:
        if tempo not in simulacao.snapshots:
            raise ValueError(
                f"O snapshot solicitado no tempo {tempo} não foi registrado "
                f"porque --passos é menor que esse tempo."
            )
        resultados.append(
            calcular_dimensao_box_counting(
                (simulacao.snapshots[tempo] == INFECTADO).astype(np.uint8)
            )
        )

    print(f"Simulação concluída | R0 teórico = {simulacao.R0:.2f}")
    print(
        f"Dimensão de Similaridade/Kolmogorov (Pico t=25): "
        f"D = {resultados[0].dimensao:.4f} (R² = {resultados[0].r2:.4f})"
    )
    print(
        f"Dimensão de Similaridade/Kolmogorov (Endêmico t=220): "
        f"D = {resultados[1].dimensao:.4f} (R² = {resultados[1].r2:.4f})"
    )

    caminhos = salvar_figuras(
        args.saida,
        simulacao,
        edo,
        args.passos,
        resultados[0],
        resultados[1],
    )
    for caminho in caminhos:
        print(f"Figura salva em: {caminho}")
