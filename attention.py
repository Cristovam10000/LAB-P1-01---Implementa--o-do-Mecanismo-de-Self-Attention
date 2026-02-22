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


if __name__ == "__main__":
    print("Testando softmax...")
    x = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    r = softmax(x)
    assert np.allclose(np.sum(r, axis=1), 1.0), "Softmax: linhas nao somam 1"
    assert np.allclose(r[1], [1/3, 1/3, 1/3]), "Softmax: distribuicao uniforme errada"
    print("  Softmax OK")

    print("\nTestando attention...")
    Q = np.array([[1.0, 0.0], [0.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    V = np.array([[10.0], [20.0]])
    print(f"  Q:\n{Q}")
    print(f"  K:\n{K}")
    print(f"  V:\n{V}")
    output, weights = scaled_dot_product_attention(Q, K, V)
    print(f"  Pesos:\n{np.round(weights, 3)}")
    print(f"  Output:\n{np.round(output, 3)}")
    assert output.shape == (2, 1), "Shape errado"
    assert np.allclose(np.sum(weights, axis=1), 1.0), "Pesos nao somam 1"
    assert np.argmax(weights[0]) == 0, "Q[0] deveria dar mais peso a K[0]"
    assert np.argmax(weights[1]) == 1, "Q[1] deveria dar mais peso a K[1]"
    print("  Attention OK")

    print("\nTodos os testes passaram!")  