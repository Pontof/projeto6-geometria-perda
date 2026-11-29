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
    pip install torch torchvision numpy pandas scikit-learn matplotlib pytest

## Reprodução (Comando Único)
    # TODO: inserir comando único que roda os testes e gera as figuras finais
