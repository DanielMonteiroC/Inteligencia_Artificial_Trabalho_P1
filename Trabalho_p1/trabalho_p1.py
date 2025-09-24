import pandas as pd
import numpy as np
from keras.models import load_model
import os

def carregar_modelo(nome_arquivo='modelo_treinado.keras'):
    if not os.path.exists(nome_arquivo):
        print(f"O arquivo do modelo '{nome_arquivo}' não foi encontrado. \nPor favor, garanta que o arquivo esteja no mesmo diretório que este script.")
        return None
    try:
        modelo = load_model(nome_arquivo)
        print("Modelo carregado com sucesso!")
        return modelo
    except Exception as e:
        print(f"Ocorreu um erro ao carregar o modelo: {e}")
        return None

colunas = ["GRE Score", "TOFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]

regras = {
    "GRE Score": (260, 340, int),
    "TOFL Score": (0, 120, int),
    "University Rating": (1, 5, int),
    "SOP": (1, 5, float),
    "LOR": (1, 5, float),
    "CGPA": (0.0, 10.0, float),
    "Research": (0, 1, int)
}

def prever_individual(modelo):
    entradas_usuario = []
    print("\n--- Modo de Previsão Individual ---")
    print("Por favor, insira os dados do candidato:")

    for coluna in colunas:
        min_val, max_val, tipo = regras[coluna]
        prompt = f"Insira '{coluna}' (Intervalo: {min_val}-{max_val}): "
        if coluna == "Research":
            prompt = f"Insira '{coluna}' (0=Não, 1=Sim): "
        
        while True:
            try:
                valor_str = input(prompt)
                valor = tipo(valor_str)
                if min_val <= valor <= max_val:
                    entradas_usuario.append(valor)
                    break
                else:
                    print(f"O valor deve estar entre {min_val} e {max_val}.")
            except ValueError:
                print(f"Por favor, insira um valor numérico.")
    
    entrada_array = np.array([entradas_usuario])
    
    previsao = modelo.predict(entrada_array)
    chance_admissao = previsao[0][0]
    
    print("\n--- Resultado da Previsão ---")
    print(f"Dados Inseridos: {entradas_usuario}")
    print(f"Chance prevista de admissão: {chance_admissao:.2%}")

def prever_em_lote_csv(modelo):
    print("\n--- Modo de Previsão em Lote (CSV) ---")
    caminho_csv = input("Por favor, digite o nome do arquivo CSV (ex: candidatos.csv): ")

    if not os.path.exists(caminho_csv):
        print(f"ERRO: O arquivo '{caminho_csv}' não foi encontrado.")
        return

    try:
        df = pd.read_csv(caminho_csv)
        print(f"\nArquivo '{caminho_csv}' carregado com sucesso. {len(df)} registros encontrados.")
        
        df_para_previsao = df[colunas]
        
        entradas_array = df_para_previsao.to_numpy()
        
        previsoes = modelo.predict(entradas_array)
        
        df['Chance of Admit (%)'] = [f"{p[0]:.2%}" for p in previsoes]
        
        print("\n--- Resultados da Previsão em Lote ---")
        print(df)

    except FileNotFoundError:
        print(f"O arquivo '{caminho_csv}' não foi encontrado.")
    except KeyError:
        print(f"O arquivo CSV deve conter todas as colunas necessárias: {colunas}")
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")

if __name__ == "__main__":
    modelo_carregado = carregar_modelo()

    if modelo_carregado:
        while True:
            print("\nQual modo de previsão você deseja usar?")
            print("1: Previsão Individual (inserir dados manualmente)")
            print("2: Previsão em Lote (usar um arquivo CSV)")
            print("3: Sair")
            
            escolha = input("Digite sua escolha (1, 2 ou 3): ")
            
            if escolha == '1':
                prever_individual(modelo_carregado)
                break
            elif escolha == '2':
                prever_em_lote_csv(modelo_carregado)
                break
            elif escolha == '3':
                print("Encerrando o programa.")
                break
            else:
                print("Escolha inválida. Por favor, digite 1, 2 ou 3.")