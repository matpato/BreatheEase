#########################################################################################
#                                                                                       #
#   BreatheEase Scholar                                                                 #
#   Dissertação de Mestrado em Engenharia Informática e de Computadores (MEIC)          #
#   ISEL - Instituto Superior de Engenharia de Lisboa                                   #
#                                                                                       #
#   @author:       Fábio Rainho                                                         #
#   @email:                                                                             #
#   @date:         23 MAR 2025                                                          #
#   @version:      1.0                                                                  #
#                                                                                       #
#   @supervisors:  Matilde Pós-de-Mina Pato, Nuno Miguel Soares Datia                   #
#   @license:      MIT (ver LICENSE.txt)                                                #
#                                                                                       #
#########################################################################################

import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import os

# # ============================================================
# # DATASET MERPY
# # ============================================================
# # CONFIGURAÇÃO: Defina o caminho do seu dataset aqui
# DATASET_PATH = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\subsets\dataset_merpy.csv"  # Altere para o caminho do seu dataset
# # CONFIGURAÇÃO: Defina o diretoria onde os gráficos serão salvos
# OUTPUT_DIR = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\validation"  # Altere para o diretoria desejado


# # ==========================================================
# # DATASET CHEBI
# # ==========================================================
# # CONFIGURAÇÃO: Defina o caminho do seu dataset aqui
# DATASET_PATH = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\subsets\dataset_ontology_chebi.csv"  # Altere para o caminho do seu dataset
# # CONFIGURAÇÃO: Defina o diretoria onde os gráficos serão salvos
# OUTPUT_DIR = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\validation\chebi"  # Altere para o diretoria desejado


# # ==========================================================
# # DATASET DOID
# # ==========================================================
# # CONFIGURAÇÃO: Defina o caminho do seu dataset aqui
# DATASET_PATH = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\subsets\dataset_ontology_doid.csv"  # Altere para o caminho do seu dataset
# # CONFIGURAÇÃO: Defina o diretoria onde os gráficos serão salvos
# OUTPUT_DIR = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\validation\doid"  # Altere para o diretoria desejado


# # ==========================================================
# # DATASET GO
# # ==========================================================
# # CONFIGURAÇÃO: Defina o caminho do seu dataset aqui
# DATASET_PATH = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\subsets\dataset_ontology_go.csv"  # Altere para o caminho do seu dataset
# # CONFIGURAÇÃO: Defina o diretoria onde os gráficos serão salvos
# OUTPUT_DIR = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\validation\go"  # Altere para o diretoria desejado


# ==========================================================
# DATASET HP
# ==========================================================
# CONFIGURAÇÃO: Defina o caminho do seu dataset aqui
DATASET_PATH = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\subsets\dataset_ontology_hp.csv"  # Altere para o caminho do seu dataset
# CONFIGURAÇÃO: Defina o diretoria onde os gráficos serão salvos
OUTPUT_DIR = r"D:\Fabio\ESCOLA\MESTRADO\DISCIPLINAS\TESE\2425\TRABALHO\1_PRÁTICA\v11\TFM6_BreatheEase_Scholar\data\results\03_dataset\validation_hp"  # Altere para o diretoria desejado


def validate_dataset(file_path, verbose=True):
    """
    Valida um dataset para o sistema de recomendação CORD-19
    
    Args:
        file_path (str): Caminho para o arquivo CSV do dataset
        verbose (bool): Se True, exibe informações detalhadas
    
    Returns:
        dict: Dicionário com resultados da validação e recomendações
    """
    
    # carregar o dataset com tratamento de tipos mistos
    try:
        # Primeiro verificar se o arquivo tem cabeçalho
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
            has_header = first_line.startswith('user,user_name,item,item_name,rating,year')
        
        if has_header:
            # Se tem cabeçalho, usar header=0 e não definir names
            df = pd.read_csv(file_path, header=0, low_memory=False)
            
            # Renomear colunas para garantir o formato padrão
            expected_columns = ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
            if list(df.columns) != expected_columns:
                df.columns = expected_columns
        else:
            # Se não tem cabeçalho, usar names
            df = pd.read_csv(file_path, names=['user', 'user_name', 'item', 'item_name', 'rating', 'year'], 
                            low_memory=False)
            
    except Exception as e:
        return {
            'is_valid': False,
            'error': f"Erro ao carregar o arquivo: {str(e)}"
        }
    
    results = {
        'is_valid': True,
        'warnings': [],
        'recommendations': {},
        'statistics': {}
    }
    
    # 1. Verificar estrutura básica
    required_columns = ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
    if not all(col in df.columns for col in required_columns):
        results['is_valid'] = False
        results['error'] = f"Colunas faltantes. Esperadas: {required_columns}, encontradas: {list(df.columns)}"
        return results
    
    # 2. Converter colunas para os tipos corretos
    try:
        # Converter user para string
        df['user'] = df['user'].astype(str)
        
        # Converter user_name para string
        df['user_name'] = df['user_name'].astype(str)
        
        # Converter item para string
        df['item'] = df['item'].astype(str)
        
        # Converter item_name para string
        df['item_name'] = df['item_name'].astype(str)
        
        # Converter rating para numérico, forçando valores inválidos para NaN
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
        
        # Verificar se há valores NaN em rating
        nan_ratings = df['rating'].isna().sum()
        if nan_ratings > 0:
            results['warnings'].append(f"Existem {nan_ratings} valores inválidos na coluna 'rating'. Eles serão tratados como 0.")
            df['rating'] = df['rating'].fillna(0)
        
        # Converter year para numérico, forçando valores inválidos para NaN
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
        
        # Verificar se há valores NaN em year
        nan_years = df['year'].isna().sum()
        if nan_years > 0:
            results['warnings'].append(f"Existem {nan_years} valores inválidos na coluna 'year'. Eles serão removidos da análise temporal.")
            
    except Exception as e:
        results['is_valid'] = False
        results['error'] = f"Erro ao converter tipos de dados: {str(e)}"
        return results
    
    # 3. Coletar estatísticas básicas
    results['statistics']['total_rows'] = len(df)
    results['statistics']['unique_users'] = df['user'].nunique()
    results['statistics']['unique_items'] = df['item'].nunique()
    results['statistics']['unique_ontologies'] = identify_ontologies(df)
    
    # 4. Verificar distribuição de interações por usuário
    user_interactions = df.groupby('user').size()
    results['statistics']['min_interactions_per_user'] = user_interactions.min()
    results['statistics']['max_interactions_per_user'] = user_interactions.max()
    results['statistics']['avg_interactions_per_user'] = user_interactions.mean()
    results['statistics']['users_with_few_interactions'] = sum(user_interactions < 3)
    
    # 5. Verificar distribuição de interações por item
    item_interactions = df.groupby('item').size()
    results['statistics']['min_interactions_per_item'] = item_interactions.min()
    results['statistics']['max_interactions_per_item'] = item_interactions.max()
    results['statistics']['avg_interactions_per_item'] = item_interactions.mean()
    
    # 6. Verificar anos de publicação (apenas valores válidos)
    valid_years = df['year'].dropna()
    if len(valid_years) > 0:
        results['statistics']['min_year'] = int(valid_years.min())
        results['statistics']['max_year'] = int(valid_years.max())
        results['statistics']['year_range'] = int(valid_years.max() - valid_years.min())
        results['statistics']['valid_years_count'] = len(valid_years)
    else:
        results['statistics']['min_year'] = None
        results['statistics']['max_year'] = None
        results['statistics']['year_range'] = None
        results['statistics']['valid_years_count'] = 0
        results['warnings'].append("Não há valores válidos na coluna 'year' para análise temporal")
    
    # 7. Classificar o tamanho do dataset
    total_interactions = len(df)
    if total_interactions < 500:
        size_category = "muito_pequeno"
    elif total_interactions < 5000:
        size_category = "pequeno"
    elif total_interactions < 50000:
        size_category = "médio"
    else:
        size_category = "grande"
    
    results['statistics']['size_category'] = size_category
    
    # 8. Verificar condições mínimas baseadas no tamanho
    min_requirements = {
        "muito_pequeno": {"min_users": 20, "min_items": 50, "min_interactions_per_user": 2},
        "pequeno": {"min_users": 50, "min_items": 100, "min_interactions_per_user": 3},
        "médio": {"min_users": 200, "min_items": 500, "min_interactions_per_user": 5},
        "grande": {"min_users": 1000, "min_items": 5000, "min_interactions_per_user": 10}
    }
    
    req = min_requirements[size_category]
    
    # Verificar usuários
    if results['statistics']['unique_users'] < req['min_users']:
        results['warnings'].append(
            f"Número de usuários único ({results['statistics']['unique_users']}) "
            f"abaixo do mínimo recomendado ({req['min_users']}) para dataset {size_category}"
        )
    
    # Verificar itens
    if results['statistics']['unique_items'] < req['min_items']:
        results['warnings'].append(
            f"Número de itens único ({results['statistics']['unique_items']}) "
            f"abaixo do mínimo recomendado ({req['min_items']}) para dataset {size_category}"
        )
    
    # Verificar interações por usuário
    if results['statistics']['min_interactions_per_user'] < req['min_interactions_per_user']:
        results['warnings'].append(
            f"{results['statistics']['users_with_few_interactions']} usuários com menos de "
            f"{req['min_interactions_per_user']} interações (mínimo recomendado)"
        )
    
    # 9. Recomendar parâmetros de configuração
    recommendations = {
        'min_user_interactions': max(2, min(10, int(results['statistics']['avg_interactions_per_user'] * 0.3))),
        'test_size': 0.2 if size_category in ["médio", "grande"] else 0.1,
        'batch_size': 32 if size_category == "muito_pequeno" else (
            64 if size_category == "pequeno" else (
            128 if size_category == "médio" else 256
        )),
        'n_epochs': 30 if size_category == "muito_pequeno" else (
            50 if size_category == "pequeno" else (
            100 if size_category == "médio" else 150
        )),
        'neg_ratio': 3 if size_category == "muito_pequeno" else (
            5 if size_category == "pequeno" else (
            7 if size_category == "médio" else 10
        ))
    }
    
    results['recommendations'] = recommendations
    
    # 10. Se houver muitos avisos, considerar o dataset inválido
    if len(results['warnings']) > 3 and size_category != "muito_pequeno":
        results['is_valid'] = False
        results['error'] = "Muitos problemas identificados no dataset"
    
    # 11. Exibir resultados se verbose=True
    if verbose:
        print_validation_report(results, file_path)
    
    return results

def identify_ontologies(df):
    """
    Identifica as ontologias presentes no dataset
    """
    ontologies = set()
    for item in df['item'].unique():
        if isinstance(item, str):
            # Verificar formato com underscore (ex: DOID_0080327)
            if '_' in item:
                ontology = item.split('_')[0]
                ontologies.add(ontology)
            # Verificar formato com dois pontos (ex: DOID:0080327)
            elif ':' in item:
                ontology = item.split(':')[0]
                ontologies.add(ontology)
    return list(ontologies)

def print_validation_report(results, file_path):
    """
    Exibe um relatório detalhado da validação
    """
    print("=" * 60)
    print("RELATÓRIO DE VALIDAÇÃO DO DATASET")
    print("=" * 60)
    print(f"Arquivo: {file_path}")
    
    if not results['is_valid']:
        print(f"DATASET INVÁLIDO: {results.get('error', 'Erro desconhecido')}")
        return
    
    print("Dataset carregado com sucesso")
    print("\nESTATÍSTICAS:")
    for key, value in results['statistics'].items():
        if key != 'size_category':
            print(f"   {key.replace('_', ' ').title()}: {value}")
    
    print(f"\nCATEGORIA DE TAMANHO: {results['statistics']['size_category'].upper()}")
    
    if results['warnings']:
        print("\n AVISOS:")
        for warning in results['warnings']:
            print(f"   • {warning}")
    else:
        print("\nNenhum problema identificado")
    
    print("\nRECOMENDAÇÕES DE PARÂMETROS:")
    for key, value in results['recommendations'].items():
        print(f"   {key}: {value}")
    
    print("\nONTOLOGIAS IDENTIFICADAS:")
    ontologies = results['statistics']['unique_ontologies']
    if ontologies:
        # Carregar dados novamente para contar itens por ontologia
        df = pd.read_csv(file_path, header=0, low_memory=False)
        df['item'] = df['item'].astype(str)
        
        for ontology in ontologies:
            # Contar itens para esta ontologia (ambos os formatos)
            count_underscore = sum(1 for item in df['item'] if item.startswith(ontology + "_"))
            count_colon = sum(1 for item in df['item'] if item.startswith(ontology + ":"))
            total_count = count_underscore + count_colon
            print(f"   {ontology}: {total_count} itens")
    else:
        print("   Nenhuma ontologia identificada (verifique o formato dos itens)")
    
    print("=" * 60)
    
    # Gerar gráficos de distribuição
    generate_distribution_plots(file_path)

def generate_distribution_plots(file_path):
    """
    Gera gráficos de distribuição para análise visual do dataset
    """
    # Criar diretoria de saída se não existir
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # Carregar dados novamente para garantir consistência
    df = pd.read_csv(file_path, header=0, low_memory=False)
    
    # Converter colunas numéricas
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    
    # Gráfico de distribuição de interações por usuário
    user_interactions = df.groupby('user').size()
    plt.figure(figsize=(10, 6))
    plt.hist(user_interactions, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Distribuição de Interações por Usuário')
    plt.xlabel('Número de Interações')
    plt.ylabel('Número de Usuários')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, 'user_interactions_distribution.png'))
    plt.close()
    
    # Gráfico de distribuição de interações por item
    item_interactions = df.groupby('item').size()
    plt.figure(figsize=(10, 6))
    plt.hist(item_interactions, bins=50, alpha=0.7, color='green', edgecolor='black')
    plt.title('Distribuição de Interações por Item')
    plt.xlabel('Número de Interações')
    plt.ylabel('Número de Itens')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, 'item_interactions_distribution.png'))
    plt.close()
    
    # Gráfico de distribuição por ano (apenas anos válidos)
    valid_years = df['year'].dropna()
    if len(valid_years) > 0:
        year_counts = valid_years.value_counts().sort_index()
        plt.figure(figsize=(10, 6))
        plt.bar(year_counts.index, year_counts.values, alpha=0.7, color='purple', edgecolor='black')
        plt.title('Distribuição de Publicações por Ano')
        plt.xlabel('Ano')
        plt.ylabel('Número de Publicações')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(OUTPUT_DIR, 'year_distribution.png'))
        plt.close()
    
    print(f"\nGráficos de distribuição salvos em: {OUTPUT_DIR}")
    print("   - user_interactions_distribution.png")
    print("   - item_interactions_distribution.png")
    if len(valid_years) > 0:
        print("   - year_distribution.png")
    else:
        print("   - year_distribution.png (não gerado por falta de dados válidos)")

if __name__ == "__main__":
    # Executar a validação com o caminho definido na variável DATASET_PATH
    results = validate_dataset(DATASET_PATH, verbose=True)
    
    # Sugestão de configuração de outros scripts
    if results['is_valid']:
        print("\n CONFIGURAÇÃO SUGERIDA PARA OS SCRIPTS:")
        print(f"# No config.ini ou nos scripts de treinamento, use:")
        print(f"min_user_interactions = {results['recommendations']['min_user_interactions']}")
        print(f"test_size = {results['recommendations']['test_size']}")
        print(f"batch_size = {results['recommendations']['batch_size']}")
        print(f"n_epochs = {results['recommendations']['n_epochs']}")
        print(f"neg_ratio = {results['recommendations']['neg_ratio']}")
        
        # Exemplo de como atualizar um arquivo de configuração
        print(f"\n Para atualizar automaticamente o config.ini, você pode:")
        print("   - Copiar e colar os valores acima")
        print("   - Ou executar um script de atualização de configuração")
    
    # Retornar código de saída apropriado
    exit(0 if results['is_valid'] else 1)