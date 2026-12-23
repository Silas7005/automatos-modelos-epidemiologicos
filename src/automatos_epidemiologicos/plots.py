"""Geração das figuras acadêmicas da simulação."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def configurar_matematica() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 300,
        }
    )


def salvar_figuras(
    diretorio_saida: Path,
    simulacao,
    edo: tuple[np.ndarray, np.ndarray, np.ndarray],
    passos: int,
    resultado_pico,
    resultado_endemico,
) -> list[Path]:
    """Cria e salva as três figuras principais."""
    diretorio_saida.mkdir(parents=True, exist_ok=True)
    caminhos: list[Path] = []
    tempo = np.arange(passos + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(tempo, simulacao.historico_S, label="Suscetíveis (AC 2D)", color="#1f77b4", lw=2)
    ax.plot(tempo, simulacao.historico_I, label="Infectados (AC 2D)", color="#d62728", lw=2)
    ax.plot(tempo, simulacao.historico_R, label="Recuperados (AC 2D)", color="#2ca02c", lw=2)
    ax.plot(tempo, edo[0], "--", color="#1f77b4", alpha=0.65, label="Suscetíveis (EDO)")
    ax.plot(tempo, edo[1], "--", color="#d62728", alpha=0.65, label="Infectados (EDO)")
    ax.plot(tempo, edo[2], "--", color="#2ca02c", alpha=0.65, label="Recuperados (EDO)")
    ax.set_title(
        f"Dinâmica SIRS Espacial (AC 2D) vs. Campo Médio (EDO) — $R_0 = {simulacao.R0:.2f}$"
    )
    ax.set_xlabel("Passos de Tempo Discretos ($t$)")
    ax.set_ylabel("Fração da População")
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    caminho = diretorio_saida / "fig1_dinamica_temporal.png"
    fig.savefig(caminho)
    plt.close(fig)
    caminhos.append(caminho)

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#f0f4f8", "#d62728", "#2ca02c"]
    )
    for axis, tempo_snapshot in zip(axes, (0, 25, 55, 220)):
        axis.imshow(simulacao.snapshots[tempo_snapshot], cmap=cmap, vmin=0, vmax=2)
        axis.set_title(f"$t = {tempo_snapshot}$")
        axis.axis("off")
    fig.suptitle(
        "Evolução Espaço-Temporal no Autômato Celular "
        "(Azul: S, Vermelho: I, Verde: R)",
        y=1.02,
    )
    fig.tight_layout()
    caminho = diretorio_saida / "fig2_snapshots_espaciais.png"
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)
    caminhos.append(caminho)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.scatter(
        resultado_pico.log_inv_r,
        resultado_pico.log_N,
        color="#d62728",
        label=f"Pico Epidêmico ($t=25$): $D={resultado_pico.dimensao:.3f}$ "
              f"($R^2={resultado_pico.r2:.3f}$)",
    )
    ax.plot(
        resultado_pico.log_inv_r,
        np.polyval(resultado_pico.coeficientes, resultado_pico.log_inv_r),
        "-",
        color="#d62728",
    )
    ax.scatter(
        resultado_endemico.log_inv_r,
        resultado_endemico.log_N,
        color="#1f77b4",
        label=f"Equilíbrio Endêmico ($t=220$): $D={resultado_endemico.dimensao:.3f}$ "
              f"($R^2={resultado_endemico.r2:.3f}$)",
    )
    ax.plot(
        resultado_endemico.log_inv_r,
        np.polyval(resultado_endemico.coeficientes, resultado_endemico.log_inv_r),
        "--",
        color="#1f77b4",
    )
    ax.set_title("Estimativa da Dimensão de Similaridade / Kolmogorov")
    ax.set_xlabel("$\\log(1/r)$")
    ax.set_ylabel("$\\log N(r)$")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    caminho = diretorio_saida / "fig3_dimensao_fractal.png"
    fig.savefig(caminho)
    plt.close(fig)
    caminhos.append(caminho)
    return caminhos
