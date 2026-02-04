import os
import sys
import pytest

def run_verification():
    print("Executando Suíte de Verificação do Perceptron...")
    
    ret_code = pytest.main(["tests", "-v"])
    
    if ret_code == 0:
        print("\nTodos os testes passaram; Implementação do Perceptron verificada com sucesso.")
        sys.exit(0)
    else:
        print("\nVerificação falhou; verifique a implementação.")
        sys.exit(1)

if __name__ == "__main__":
    run_verification()
