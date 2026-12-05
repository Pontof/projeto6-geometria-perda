# Projeto 6: Geometria da Perda em Aprendizado de Máquina

## Objetivo
Investigar a geometria local da função de perda (gradiente, derivadas direcionais de segunda ordem, Hessiana e informação de Fisher) ao longo do treinamento de classificadores (Subprojetos 6A e 6B).

## Estrutura do Repositório
- `src/`: Núcleo matemático (produto Hessiana-vetor, iteração de potência, estimador de traço de Hutchinson) e modelos.
- `tests/`: Testes automatizados validando as implementações contra matrizes exatas e diferenciação automática.
- `notebooks/`: Narrativa explicativa e análise exploratória.
- `experiments/`: Scripts e configurações para reprodução dos experimentos 6A e 6B.
- `figures/`: Figuras geradas automaticamente pelos scripts.

## Instalação
As dependências estão em `pyproject.toml`. Na raiz do repositório:

    uv sync

## Reprodução do Subprojeto 6A
    uv run pytest -v && uv run python experiments/exp_6a.py

## Experimentos do Subprojeto 6B

Execute da raiz do repositório, após instalar as dependências:

    uv run python -m experiments.b2_lambda_max --measure-schedule h104-sintetico
    uv run python -m experiments.b2_fisher --measure-every 10
    uv run python -m experiments.b2_reescala

Para repetir o protocolo MNIST do plano (mesmas 5 mil imagens entre sementes,
5 sementes, 4 taxas e 1.500 épocas; requer o download inicial via `torchvision`):

    uv run python -m experiments.b2_lambda_max --dataset mnist --epochs 1500
    uv run python -m experiments.b2_fisher --dataset mnist --epochs 1500 --measure-every 1

Os dois primeiros scripts usam MLP com `tanh`, lote completo, cinco sementes,
20% de rótulos efetivamente corrompidos e quatro taxas de aprendizado em escala
logarítmica. Com MNIST, as imagens são fixas entre sementes, enquanto a corrupção
dos rótulos e a inicialização do modelo variam por semente. Nos arquivos
sintéticos, H10.4 usa a grade `h104-sintetico` (250 medições) e H10.5 mede a
cada 10 épocas; sem esses argumentos, os scripts medem toda época. No MNIST,
as estimativas espectrais são registradas a cada época. Os vetores são inicializados com 20
passos e atualizados com duas iterações quentes por época para Lanczos e potência.
O experimento de reescala
usa regressão logística sintética com fatores 1, 10 e 100 e compara GD,
Newton/IRLS e gradiente natural amortecido (`F + 1e-3 I`). Figuras são salvas em
`figures/` e os resultados numéricos
por semente em `experiments/results/` (arquivos `.npz`). O custo médio por
iteração de treino e por estimativa espectral também é impresso.

As primeiras seções de resultados em `notebooks/hipoteses_B2.ipynb` preservam
execuções históricas com outras taxas. As seções de execuções corrigidas e os
arquivos `experiments/results/` registram as rodadas atuais; o MNIST segue o
horizonte de 1.500 épocas e as medições espectrais ocorrem em todas as épocas.

## Divisão das atividades

### Subprojeto 6A

Alexandre Areas: (teoria e veriﬁcação): Proposições 10.5 e 10.6; testes que comparam
as fórmulas fechadas com a diferenciação automática; seção de modelo do relatório.

Gabriel Brito: (experimentos): injeção de ruído reprodutível, laço de treino com
registro, cálculo das estatísticas de trajetória e das AUROC, figuras.

### Subprojeto 6B

Murilo Sardinha: (teoria e métodos): Proposições 10.7-10.9; implementação de New-
ton/IRLS e do gradiente natural amortecido com testes.

Carlos Vítor Alvim: (espectro e dinâmica): monitoramento de λmax(H) e λmax(F) durante
o treino; experimentos de passo e de reescala; figuras.
