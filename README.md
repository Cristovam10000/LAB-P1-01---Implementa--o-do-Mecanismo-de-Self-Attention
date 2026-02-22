# LAB P1-01: Implementacao do Mecanismo de Self-Attention

Trabalho da disciplina de Topicos em IA — implementacao do **Scaled Dot-Product Attention** conforme descrito no paper *"Attention Is All You Need"* (Vaswani et al., 2017), utilizando Python e NumPy.

## Sobre o Projeto

O mecanismo de **Self-Attention** e o bloco fundamental da arquitetura Transformer, usada em modelos como GPT e BERT. Ele permite que cada elemento de uma sequencia "preste atencao" em todos os outros elementos, aprendendo quais partes sao mais relevantes para cada posicao.

Este projeto implementa a versao **Scaled Dot-Product Attention**, que recebe tres matrizes — Query (Q), Key (K) e Value (V) — e calcula uma saida ponderada onde os pesos refletem a similaridade entre as queries e as keys.

## Estrutura do Repositorio

| Arquivo | Descricao |
|---|---|
| `attention.py` | Implementacao das funcoes `softmax` e `scaled_dot_product_attention` |
| `test_attention.py` | Script de testes que valida a implementacao com exemplos numericos |
| `requirements.txt` | Dependencias do projeto (NumPy) |

## Como Executar

**Pre-requisitos:** Python 3.10+

```bash
# 1. Criar e ativar um ambiente virtual (opcional, mas recomendado)
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Rodar os testes
python test_attention.py
```

## Equacao Implementada

A implementacao segue a formula do paper original:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

### Passo a passo

**1. Matrizes de entrada (Q, K, V)**

- **Q (Query):** representa "o que eu estou procurando" — cada linha e uma consulta
- **K (Key):** representa "o que eu tenho para oferecer" — cada linha e uma chave
- **V (Value):** representa "a informacao associada" — cada linha e o valor que sera retornado

As tres matrizes tem `seq_len` linhas (uma por token da sequencia). Q e K tem `d_k` colunas, e V tem `d_v` colunas.

**2. Produto escalar QK^T**

```
scores = Q @ K^T    ->  shape: (seq_len, seq_len)
```

Calcula a similaridade entre cada par de query e key. Um valor alto na posicao `[i][j]` significa que o token `i` considera o token `j` relevante.

**3. Normalizacao por sqrt(d_k) — Scaling Factor**

```
scaled_scores = scores / sqrt(d_k)
```

Essa divisao e essencial. Sem ela, quando `d_k` e grande, o produto escalar gera valores muito altos em magnitude. Isso faz o softmax saturar — ou seja, retornar valores extremos proximos de 0 ou 1 — o que reduz os gradientes quase a zero e prejudica o treinamento. Dividir por `sqrt(d_k)` mantem a variancia dos scores controlada, garantindo que o softmax opere em uma faixa onde os gradientes sao uteis.

**4. Softmax (linha a linha)**

```
attention_weights = softmax(scaled_scores)    ->  shape: (seq_len, seq_len)
```

Transforma cada linha de scores em uma distribuicao de probabilidade (valores entre 0 e 1 que somam 1). Assim, cada token tem um conjunto de pesos indicando quanta atencao ele da a cada outro token.

**5. Multiplicacao por V**

```
output = attention_weights @ V    ->  shape: (seq_len, d_v)
```

Cada linha do output e uma media ponderada dos valores em V, onde os pesos vem da etapa anterior. Tokens mais similares (segundo Q e K) contribuem mais para o resultado.

## Detalhes da Implementacao

### `softmax(x)`

Aplica softmax linha a linha. Usa um truque de **estabilidade numerica**: subtrai o valor maximo de cada linha antes de calcular as exponenciais. Isso evita overflow (numeros grandes demais para o computador representar), sem alterar o resultado matematico, ja que `softmax(x) == softmax(x - c)` para qualquer constante `c`.

### `scaled_dot_product_attention(q, k, v)`

Implementa os 4 passos descritos acima, retornando tanto o output final quanto a matriz de pesos de atencao (util para visualizacao e debug).

## Exemplo de Input/Output

```
Q = [[1.0, 0.0],      K = [[1.0, 0.0],      V = [[10.0],
     [0.0, 1.0]]           [0.0, 1.0]]           [20.0]]
```

**Pesos de atencao:**
```
[[0.622, 0.378],
 [0.378, 0.622]]
```

**Output:**
```
[[13.78],
 [16.22]]
```

**Interpretacao:** Q[0] = [1, 0] e mais similar a K[0] = [1, 0] do que a K[1] = [0, 1], por isso o peso 0.622 vai para V[0] = 10 e o peso 0.378 vai para V[1] = 20. O resultado para a primeira linha e `0.622 * 10 + 0.378 * 20 = 13.78`. A mesma logica se aplica a segunda linha, mas com pesos invertidos.

## Tecnologias

- **Python 3.10+**
- **NumPy** >= 1.24.0 — operacoes de algebra linear (produto matricial, exponencial, etc.)
