import numpy as np

def softmax(x: np.ndarray) -> np.ndarray:
    """Aplica a função softmax linha a linha em uma matriz
    vou utilizar um truque no caso vou subtrair o valor maximo de cada linha antes da exponenciação para evitar overflow numérico"""

    #Subraindo o máximo de cada linha para estabilidade numerica
    x_shifted = x - np.max(x, axis = -1, keepdims = True)

    exponentials = np.exp(x_shifted)
    sum_exponentials = np.sum(exponentials, axis = -1, keepdims = True)

    return exponentials / sum_exponentials

def scaled_dot_product_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
     """Calcula o Scaled Dot-Product Attention.

    Implementa a fórmula:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

    Args:
        q: Matriz Q com shape (seq_len, d_k).
        k:   Matriz K com shape (seq_len, d_k).
        v: Matriz V com shape (seq_len, d_v).

    Returns:
        output:            Matriz de saída com shape (seq_len, d_v).
        attention_weights: Pesos de atenção com shape (seq_len, seq_len).
    """
     d_k = k.shape[-1]

     # 1. Produto escalar entre Q e K transposto: (seq_len, seq_len)
     scores = np.dot(q, k.T)

     # 2. Scaling: divide pela raiz quadrada da dimensão das chaves
     scaling_factor = np.sqrt(d_k)
     scaled_scores = scores / scaling_factor

     # 3. Softmax aplicado linha a linha
     attention_weights = softmax(scaled_scores)

     # 4. Multiplicação pelos Values
     output = np.dot(attention_weights, v)

     return output, attention_weights