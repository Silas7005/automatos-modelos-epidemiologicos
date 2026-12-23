"""Modelo SIRS em um autômato celular bidimensional."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import convolve2d

SUSCETIVEL = 0
INFECTADO = 1
RECUPERADO = 2


@dataclass(frozen=True)
class ParametrosSIRS:
    """Parâmetros epidemiológicos utilizados pelo modelo."""

    tamanho: int = 128
    beta: float = 0.42
    gamma: float = 0.10
    mu: float = 0.005
    omega: float = 0.015
    p_inf_inicial: float = 0.005
    seed: int = 42

    def __post_init__(self) -> None:
        if self.tamanho < 2:
            raise ValueError("O tamanho da grade deve ser pelo menos 2.")
        if not 0.0 < self.p_inf_inicial <= 1.0:
            raise ValueError("p_inf_inicial deve estar em (0, 1].")
        for nome, valor in (
            ("beta", self.beta),
            ("gamma", self.gamma),
            ("mu", self.mu),
            ("omega", self.omega),
        ):
            if not 0.0 <= valor <= 1.0:
                raise ValueError(f"{nome} deve estar no intervalo [0, 1].")
        if self.gamma + self.mu <= 0.0:
            raise ValueError("gamma e mu não podem ser zero simultaneamente.")
        if self.gamma + self.mu > 1.0:
            raise ValueError("A soma gamma + mu não pode exceder 1.")
        if self.omega + self.mu > 1.0:
            raise ValueError("A soma omega + mu não pode exceder 1.")


class EpidemiaAutomatoCelular:
    """Autômato celular 2D estocástico com atualização síncrona."""

    def __init__(self, parametros: ParametrosSIRS | None = None, **kwargs):
        if parametros is not None and kwargs:
            raise TypeError("Use ParametrosSIRS ou argumentos nomeados, não ambos.")

        self.parametros = parametros or ParametrosSIRS(**kwargs)
        p = self.parametros
        self.L = p.tamanho
        self.N_celulas = p.tamanho * p.tamanho
        self.beta = p.beta
        self.gamma = p.gamma
        self.mu = p.mu
        self.omega = p.omega
        self.R0 = p.beta / (p.gamma + p.mu)
        self.rng = np.random.default_rng(p.seed)

        self.grade = np.zeros((self.L, self.L), dtype=np.uint8)
        n_iniciais = max(1, int(round(self.N_celulas * p.p_inf_inicial)))
        indices = self.rng.choice(self.N_celulas, n_iniciais, replace=False)
        self.grade.flat[indices] = INFECTADO

        self.kernel_moore = np.array(
            [[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8
        )
        self.historico_S: list[float] = []
        self.historico_I: list[float] = []
        self.historico_R: list[float] = []
        self.snapshots: dict[int, np.ndarray] = {}

    def passo_temporal(self) -> None:
        """Executa uma atualização síncrona em toda a grade."""
        infectados_bin = (self.grade == INFECTADO).astype(np.uint8)
        vizinhos_inf = convolve2d(
            infectados_bin,
            self.kernel_moore,
            mode="same",
            boundary="wrap",
        )

        nova_grade = self.grade.copy()
        rand_inf = self.rng.random((self.L, self.L))
        prob_infeccao = 1.0 - (1.0 - self.beta / 8.0) ** vizinhos_inf
        mask_S = self.grade == SUSCETIVEL
        nova_grade[mask_S & (rand_inf < prob_infeccao)] = INFECTADO

        rand_I = self.rng.random((self.L, self.L))
        mask_I = self.grade == INFECTADO
        nova_grade[mask_I & (rand_I < self.gamma)] = RECUPERADO
        nova_grade[
            mask_I
            & (rand_I >= self.gamma)
            & (rand_I < self.gamma + self.mu)
        ] = SUSCETIVEL

        rand_R = self.rng.random((self.L, self.L))
        mask_R = self.grade == RECUPERADO
        nova_grade[mask_R & (rand_R < self.omega + self.mu)] = SUSCETIVEL

        self.grade = nova_grade

    def executar(
        self,
        passos: int = 250,
        tempos_snapshot: tuple[int, ...] = (0, 25, 55, 220),
    ) -> None:
        """Executa a simulação e registra frações populacionais e snapshots."""
        if passos < 0:
            raise ValueError("O número de passos não pode ser negativo.")

        for tempo in range(passos + 1):
            self.historico_S.append(np.count_nonzero(self.grade == SUSCETIVEL) / self.N_celulas)
            self.historico_I.append(np.count_nonzero(self.grade == INFECTADO) / self.N_celulas)
            self.historico_R.append(np.count_nonzero(self.grade == RECUPERADO) / self.N_celulas)

            if tempo in tempos_snapshot:
                self.snapshots[tempo] = self.grade.copy()

            if tempo < passos:
                self.passo_temporal()


def resolver_edo_sirs(
    passos: int,
    s0: float,
    i0: float,
    r0: float,
    beta: float,
    gamma: float,
    mu: float,
    omega: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve o sistema determinístico SIRS de campo médio."""

    def sistema(_tempo: float, estado: np.ndarray) -> list[float]:
        suscetiveis, infectados, recuperados = estado
        dS = mu - beta * suscetiveis * infectados - mu * suscetiveis + omega * recuperados
        dI = beta * suscetiveis * infectados - (gamma + mu) * infectados
        dR = gamma * infectados - (mu + omega) * recuperados
        return [dS, dI, dR]

    t_eval = np.arange(passos + 1, dtype=float)
    sol = solve_ivp(
        sistema,
        (0.0, float(passos)),
        (s0, i0, r0),
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Falha na integração da EDO SIRS: {sol.message}")
    return sol.y
