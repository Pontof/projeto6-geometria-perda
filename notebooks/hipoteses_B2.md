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

## Condições e limitações (a preencher depois)
- Condições em que o resultado vale: (...)
- Limitações: (...)