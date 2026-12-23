# Autômatos celulares em modelos epidemiológicos

Projeto acadêmico de simulação epidemiológica usando um autômato celular
bidimensional SIRS com demografia. O programa compara a dinâmica espacial
estocástica com a solução determinística de campo médio e estima a dimensão
fractal da população infectada por contagem de caixas.

## Objetivos

- Simular transições S -> I -> R -> S em uma grade periódica 2D.
- Comparar o modelo espacial com o modelo SIRS em equações diferenciais.
- Estimar a dimensão de similaridade/box-counting em momentos de pico e estado endêmico.
- Registrar condições iniciais e parâmetros em uma interface de linha de comando.

## Estrutura

```text
.
├── src/automatos_epidemiologicos/
│   ├── model.py       # parâmetros e dinâmica do autômato celular
│   ├── analysis.py    # contagem de caixas e ajuste log-log
│   ├── plots.py       # geração das figuras científicas
│   └── main.py        # interface de linha de comando
├── tests/             # testes focados em regressão numérica
├── resultados/figuras/  # figuras geradas pela execução
├── requirements.txt
└── simulacao_epidemio_ca.py
```

## Instalação

Requer Python 3.10 ou superior:

```powershell
python -m pip install -r requirements.txt
```

## Execução

Execução com os parâmetros padrão:

```powershell
python simulacao_epidemio_ca.py
```

Os resultados são gravados em `resultados/figuras/`. Os parâmetros podem ser
alterados pela CLI:

```powershell
python simulacao_epidemio_ca.py --tamanho 128 --passos 250 --beta 0.42 --gamma 0.10 --mu 0.005 --omega 0.015 --seed 42
```

Use `python simulacao_epidemio_ca.py --help` para ver todas as opções.

## Testes

```powershell
python -m unittest discover -s tests -v
```

## Reprodutibilidade

Os sorteios usam `numpy.random.Generator` com uma semente padrão fixa.
Consequentemente, a mesma combinação de parâmetros e semente gera o mesmo
resultado.

## Metodologia

O modelo utiliza vizinhança de Moore com oito vizinhos e contorno periódico
(toroidal). A transmissão é calculada pela probabilidade
`1 - (1 - beta/8)^k`, em que `k` é o número de vizinhos infectados.

A comparação determinística resolve o sistema SIRS de campo médio:

- `dS/dt = mu - beta*S*I - mu*S + omega*R`
- `dI/dt = beta*S*I - (gamma + mu)*I`
- `dR/dt = gamma*I - (mu + omega)*R`

## Referências

- Keeling, M. J., & Rohani, P. (2008). *Modeling Infectious Diseases in Humans
  and Animals*. Princeton University Press.
- Schiff, J. L. (2008). *Cellular Automata: A Discrete View of the World*. Wiley.
