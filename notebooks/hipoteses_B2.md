# Hipóteses do Estudante B2 (Subprojeto 6B)

Escritas antes da execução dos experimentos.

## Pergunta orientadora
Como se relacionam, ao longo do treinamento, o espectro da Hessiana,
o da matriz de Fisher e o passo do gradiente descendente?

## H10.4: saturação do autovalor dominante em 2/η
- **Enunciado:** em treino com lote completo e passo fixo η, λmax(H)
  cresce até aproximadamente 2/η e oscila em torno desse valor, em vez
  de divergir.
- **Contexto (Cálculo II):** no modelo quadrático local, o gradiente
  descendente diverge se λmax > 2/η.
- **Previsão:** nas curvas de λmax(H) × época, para cada um dos 4 valores
  de η, o autovalor se aproxima da linha 2/η e fica perto dela.
- **Como medir:** λmax(H) por iteração de potências a cada época,
  MLP com tanh, 5 sementes por η.
- **Quando consideramos refutada:** se λmax(H) ficar muito abaixo de 2/η
  durante todo o treino, ou se ultrapassar 2/η e a perda divergir.

## H10.5: Hessiana e Fisher se aproximam
- **Enunciado:** a diferença relativa entre λmax(H) e λmax(F) diminui
  quando a perda de treino tende a zero.
- **Previsão:** |λmax(H) − λmax(F)| / λmax(H) decresce com as épocas.
- **Como medir:** λmax(F) por iteração de potências com o produto Fisher-vetor.
- **Quando consideramos refutada:** se a diferença relativa não diminuir
  ou aumentar.

## H10.6: sensibilidade à reescala das entradas
- **Enunciado:** o número de iterações do gradiente natural amortecido é
  praticamente insensível a reescalas das entradas, enquanto o do gradiente
  descendente cresce com o número de condição.
- **Previsão:** com fatores 1, 10 e 100 numa variável, as iterações do
  gradiente descendente aumentam bastante; as do gradiente natural
  variam pouco.
- **Como medir:** iterações até tolerância fixa, 5 sementes.
- **Quando consideramos refutada:** se o gradiente natural também piorar
  com a reescala, ou se o gradiente descendente não piorar.

---

# Registro de execuções (adicionado após a escrita das hipóteses)

As hipóteses e previsões acima foram escritas e commitadas antes de
qualquer execução. As seções abaixo foram acrescentadas depois.

## Execução 1 (exploratória, dados sintéticos)
- Configuração: MLP (20-32-3, tanh), lote completo, 500 exemplos
  sintéticos sem ruído, 1 semente, η ∈ {0,1; 0,3; 1; 3}.
- Resultado: λmax(H) subiu até ≈ 0,7 e depois caiu; só para η = 3 o
  autovalor cruzou 2/η, e por pouco. Para os demais η, o limite 2/η nunca
  foi atingido, e a perda caiu quase a zero.
- Conclusão: essa configuração não permitiu testar a H10.4. Os dados eram
  fáceis demais e a perda zerou antes de a curvatura chegar ao limite.

## Mudanças feitas depois da Execução 1 (declaradas)
- Valores de η alterados para {1; 2; 3; 5}, escolhidos por tentativa para
  que 2/η ficasse na faixa de curvatura observada (≈ 0,4 a 2).
- Acrescentado ruído de 20% nos rótulos.
- Medições mais frequentes no início do treino e 5 sementes.
- Estas escolhas foram feitas após ver o primeiro resultado.

## Execução 2 (sintético, 5 sementes, 20% de ruído)
- Configuração: mesma rede, η ∈ {1; 2; 3; 5}, 1500 épocas, λmax por
  iteração de potências (20 passos).
- Nenhuma das 20 execuções divergiu.
- Valores lidos da figura (aproximados):

| η | 2/η | Comportamento de λmax(H) |
|---|-----|--------------------------|
| 1 | 2,0 | pico ≈ 1,05, abaixo do limite |
| 2 | 1,0 | pico ≈ 1,0, encosta no limite |
| 3 | 0,67 | platô ≈ 0,7 a 0,8, ligeiramente acima do limite |
| 5 | 0,4 | pico ≈ 0,95, depois platô ≈ 0,5, acima do limite; a perda sobe e volta a cair |

- Em todos os casos λmax(H) cai no final, quando a perda tende a zero.

## Status das hipóteses
- **H10.4:** parcialmente apoiada. Para η = 2, 3 e 5, λmax(H) alcança ou
  ultrapassa 2/η sem divergência (platô 10% a 25% acima do limite). Para
  η = 1 a hipótese não foi testada. Não está confirmada de forma
  definitiva: faltam dados reais (MNIST).
- **H10.5:** ainda não testada.
- **H10.6:** ainda não testada.

# Condições e limitações

## Em que condições o resultado vale
- Rede de uma camada oculta com tanh, entropia cruzada, lote completo,
  dados sintéticos com 20% de ruído nos rótulos.
- Gradiente descendente com passo fixo.

## Limitações
- Dados sintéticos; falta repetir com o subconjunto do MNIST.
- Valores de η escolhidos depois de ver o primeiro resultado, e não
  exatamente em escala logarítmica como previsto no plano.
- λmax(H) estimado por iteração de potências com 20 passos; o erro dessa
  estimativa não foi quantificado.
- A curva exibida é a média de 5 sementes; a faixa mostrada vai do
  mínimo ao máximo.
- O platô fica acima de 2/η (10% a 25%), e não exatamente em torno dele.
  Uma explicação possível é que o modelo quadrático só vale localmente,
  mas isso não foi testado.
- Para η = 1 o limite não foi atingido, então a hipótese não pôde ser
  avaliada nesse caso.

## Execução 3 (H10.5, sintético, 5 sementes, 20% de ruído)
- Configuração: mesma rede e dados da Execução 2; η ∈ {1; 2; 3};
  λmax(H) e λmax(F) por iteração de potências (20 passos).
- Resultado: λmax(H) e λmax(F) quase coincidem durante todo o treino.
  A diferença relativa fica num platô de ≈ 1,5% a 2% por centenas de
  épocas, enquanto a perda de treino cai de ≈ 1 para ≈ 10⁻³. Plotada
  contra a perda (e não contra a época), a diferença também é plana.
  As oscilações com perda alta são transitórias.
- Status da H10.5: não apoiada nesta configuração. H e F são próximas
  (~2%), mas a diferença relativa não tende a zero com a perda.
- Explicações possíveis, não testadas: (i) o G-term e o H-term escalam
  ambos com o resíduo, mantendo a razão constante; (ii) erro da
  iteração de potências com 20 passos.