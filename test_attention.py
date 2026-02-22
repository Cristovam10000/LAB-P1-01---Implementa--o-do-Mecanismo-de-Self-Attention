import numpy as np
from attention import softmax, scaled_dot_product_attention


if __name__ == "__main__":
    np.set_printoptions(formatter={'float': lambda x: f'{x:.2f}'})

    print("Testando softmax...")
    x = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    r = softmax(x)
    print(f"  Input:\n{np.round(x, 1)}")
    print(f"  Output:\n{np.round(r, 4)}")
    assert np.allclose(np.sum(r, axis=1), 1.0), "Softmax: linhas nao somam 1"
    assert np.allclose(r[1], [1/3, 1/3, 1/3]), "Softmax: distribuicao uniforme errada"
    print("  Softmax OK")

  
    print("\nTestando attention...")
    Q = np.array([[1.0, 0.0], [0.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    V = np.array([[10.0], [20.0]])
    print(f"  Q:\n{np.round(Q, 1)}")
    print(f"  K:\n{np.round(K, 1)}")
    print(f"  V:\n{np.round(V, 1)}")
    output, weights = scaled_dot_product_attention(Q, K, V)
    print(f"  Pesos:\n{np.round(weights, 3)}")
    print(f"  Output:\n{np.round(output, 3)}")
    assert output.shape == (2, 1), "Shape errado"
    assert np.allclose(np.sum(weights, axis=1), 1.0), "Pesos nao somam 1"
    assert np.argmax(weights[0]) == 0, "Q[0] deveria dar mais peso a K[0]"
    assert np.argmax(weights[1]) == 1, "Q[1] deveria dar mais peso a K[1]"
    print("  Attention OK")

    print("\nTodos os testes passaram!")
