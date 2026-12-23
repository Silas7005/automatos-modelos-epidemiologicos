import unittest

import numpy as np

from src.automatos_epidemiologicos.analysis import (
    calcular_dimensao_box_counting,
)
from src.automatos_epidemiologicos.model import (
    INFECTADO,
    EpidemiaAutomatoCelular,
    ParametrosSIRS,
    resolver_edo_sirs,
)


class TesteSimulacao(unittest.TestCase):
    def test_reproducibilidade_da_simulacao(self):
        parametros = ParametrosSIRS(tamanho=32, seed=7)

        primeira = EpidemiaAutomatoCelular(parametros)
        primeira.executar(passos=20)
        segunda = EpidemiaAutomatoCelular(parametros)
        segunda.executar(passos=20)

        np.testing.assert_array_equal(primeira.grade, segunda.grade)
        self.assertEqual(primeira.historico_S, segunda.historico_S)

    def test_totais_do_historico_somam_um(self):
        simulacao = EpidemiaAutomatoCelular(
            ParametrosSIRS(tamanho=16, seed=3)
        )
        simulacao.executar(passos=10)

        for suscetiveis, infectados, recuperados in zip(
            simulacao.historico_S,
            simulacao.historico_I,
            simulacao.historico_R,
        ):
            self.assertAlmostEqual(
                suscetiveis + infectados + recuperados,
                1.0,
                places=12,
            )

    def test_dimensao_box_counting_retorna_resultado(self):
        grade = np.zeros((32, 32), dtype=np.uint8)
        grade[10:20, 12:22] = INFECTADO

        resultado = calcular_dimensao_box_counting(grade)

        self.assertGreater(resultado.dimensao, 0.0)
        self.assertGreaterEqual(resultado.r2, 0.0)
        self.assertLessEqual(resultado.r2, 1.0)

    def test_solucao_edo_retorna_tres_series(self):
        resultado = resolver_edo_sirs(
            passos=10,
            s0=0.99,
            i0=0.01,
            r0=0.0,
            beta=0.42,
            gamma=0.10,
            mu=0.005,
            omega=0.015,
        )
        self.assertEqual(len(resultado), 3)
        self.assertEqual(resultado[0].shape, (11,))


if __name__ == "__main__":
    unittest.main()
