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

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional

# ============================================================
# IMPORTAÇÃO DAS BIBLIOTECAS DO PROJETO
# ============================================================
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

# ============================================================
# FUNÇÕES DE VALIDAÇÃO
# ============================================================

def identify_ontologies(df: pd.DataFrame) -> List[str]:
    """Identifica as ontologias presentes no dataset."""
    ontologies = set()
    for item in df['item'].unique():
        if isinstance(item, str):
            if '_' in item:
                ontology = item.split('_')[0]
                ontologies.add(ontology)
            elif ':' in item:
                ontology = item.split(':')[0]
                ontologies.add(ontology)
    return list(ontologies)

def calculate_sparsity(df: pd.DataFrame) -> float:
    """
    Calcula a esparsidade do dataset.
    Esparsidade = 1 - (interações totais / (utilizadores únicos * itens únicos))
    """
    n_users = df['user'].nunique()
    n_items = df['item'].nunique()
    total_interactions = len(df)
    if n_users == 0 or n_items == 0:
        return 1.0
    density = total_interactions / (n_users * n_items)
    sparsity = 1 - density
    return round(sparsity, 6)

def validate_dataset(file_path: str, output_dir: Optional[str] = None, verbose: bool = True) -> Dict[str, Any]:
    """
    Valida um dataset e retorna um dicionário com estatísticas e recomendações.
    Se output_dir for fornecido, gera gráficos nesse diretoria.
    """
    # Carregar dataset
    try:
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
            has_header = first_line.startswith('user,user_name,item,item_name,rating,year')
        
        if has_header:
            df = pd.read_csv(file_path, header=0, low_memory=False)
            expected_columns = ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
            if list(df.columns) != expected_columns:
                df.columns = expected_columns
        else:
            df = pd.read_csv(file_path, names=['user', 'user_name', 'item', 'item_name', 'rating', 'year'],
                             low_memory=False)
    except Exception as e:
        return {
            'is_valid': False,
            'error': f"Erro ao carregar o arquivo: {str(e)}",
            'file_path': file_path
        }
    
    results = {
        'is_valid': True,
        'warnings': [],
        'recommendations': {},
        'statistics': {},
        'file_path': file_path
    }
    
    # Verificar colunas
    required_columns = ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
    if not all(col in df.columns for col in required_columns):
        results['is_valid'] = False
        results['error'] = f"Colunas faltantes. Esperadas: {required_columns}, encontradas: {list(df.columns)}"
        return results
    
    # Converter tipos
    try:
        df['user'] = df['user'].astype(str)
        df['user_name'] = df['user_name'].astype(str)
        df['item'] = df['item'].astype(str)
        df['item_name'] = df['item_name'].astype(str)
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
        nan_years = df['year'].isna().sum()
        if nan_years > 0:
            results['warnings'].append(f"{nan_years} valores inválidos na coluna 'year'")
    except Exception as e:
        results['is_valid'] = False
        results['error'] = f"Erro na conversão de tipos: {str(e)}"
        return results
    
    # Estatísticas básicas
    total_interactions = len(df)
    n_users = df['user'].nunique()
    n_items = df['item'].nunique()
    
    user_interactions = df.groupby('user').size()
    item_interactions = df.groupby('item').size()
    
    results['statistics'] = {
        'total_rows': total_interactions,
        'unique_users': n_users,
        'unique_items': n_items,
        'unique_ontologies': identify_ontologies(df),
        'min_interactions_per_user': int(user_interactions.min()),
        'max_interactions_per_user': int(user_interactions.max()),
        'avg_interactions_per_user': float(round(user_interactions.mean(), 2)),
        'users_with_few_interactions': int(sum(user_interactions < 3)),
        'min_interactions_per_item': int(item_interactions.min()),
        'max_interactions_per_item': int(item_interactions.max()),
        'avg_interactions_per_item': float(round(item_interactions.mean(), 2)),
    }
    
    # Análise temporal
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
        results['warnings'].append("Sem valores válidos na coluna 'year'")
    
    # Classificação de tamanho
    total = total_interactions
    if total < 500:
        size_category = "muito_pequeno"
    elif total < 5000:
        size_category = "pequeno"
    elif total < 50000:
        size_category = "médio"
    else:
        size_category = "grande"
    results['statistics']['size_category'] = size_category
    
    # Cálculo da esparsidade
    sparsity = calculate_sparsity(df)
    results['statistics']['sparsity'] = sparsity
    results['statistics']['density'] = round(1 - sparsity, 6)
    
    # Condições mínimas
    min_requirements = {
        "muito_pequeno": {"min_users": 20, "min_items": 50, "min_interactions_per_user": 2},
        "pequeno": {"min_users": 50, "min_items": 100, "min_interactions_per_user": 3},
        "médio": {"min_users": 200, "min_items": 500, "min_interactions_per_user": 5},
        "grande": {"min_users": 1000, "min_items": 5000, "min_interactions_per_user": 10}
    }
    req = min_requirements[size_category]
    
    if n_users < req['min_users']:
        results['warnings'].append(f"Usuários ({n_users}) abaixo do mínimo ({req['min_users']}) para {size_category}")
    if n_items < req['min_items']:
        results['warnings'].append(f"Itens ({n_items}) abaixo do mínimo ({req['min_items']}) para {size_category}")
    if user_interactions.min() < req['min_interactions_per_user']:
        results['warnings'].append(f"Existem utilizadores com < {req['min_interactions_per_user']} interações")
    
    # Recomendações de parâmetros
    avg_inter = results['statistics']['avg_interactions_per_user']
    results['recommendations'] = {
        'min_user_interactions': max(2, min(10, int(avg_inter * 0.3))),
        'test_size': 0.2 if size_category in ["médio", "grande"] else 0.1,
        'batch_size': 32 if size_category == "muito_pequeno" else (64 if size_category == "pequeno" else (128 if size_category == "médio" else 256)),
        'n_epochs': 30 if size_category == "muito_pequeno" else (50 if size_category == "pequeno" else (100 if size_category == "médio" else 150)),
        'neg_ratio': 3 if size_category == "muito_pequeno" else (5 if size_category == "pequeno" else (7 if size_category == "médio" else 10))
    }
    
    # Decisão de validade
    if len(results['warnings']) > 3 and size_category != "muito_pequeno":
        results['is_valid'] = False
        results['error'] = "Demasiados problemas identificados"
    
    # Gerar gráficos se solicitado
    if output_dir:
        generate_distribution_plots(df, output_dir, file_path)
    
    if verbose:
        print_validation_report(results)
    
    return results

def generate_distribution_plots(df: pd.DataFrame, output_dir: str, original_file_path: str) -> None:
    """Gera gráficos de distribuição e guarda em output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    
    # Interações por utilizador
    user_interactions = df.groupby('user').size()
    plt.figure(figsize=(10, 6))
    plt.hist(user_interactions, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Distribuição de Interações por Utilizador')
    plt.xlabel('Número de Interações')
    plt.ylabel('Número de Utilizadores')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'user_interactions_distribution.png'))
    plt.close()
    
    # Interações por item
    item_interactions = df.groupby('item').size()
    plt.figure(figsize=(10, 6))
    plt.hist(item_interactions, bins=50, alpha=0.7, color='green', edgecolor='black')
    plt.title('Distribuição de Interações por Item')
    plt.xlabel('Número de Interações')
    plt.ylabel('Número de Itens')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'item_interactions_distribution.png'))
    plt.close()
    
    # Distribuição por ano
    valid_years = df['year'].dropna()
    if len(valid_years) > 0:
        year_counts = valid_years.value_counts().sort_index()
        plt.figure(figsize=(10, 6))
        plt.bar(year_counts.index, year_counts.values, alpha=0.7, color='purple', edgecolor='black')
        plt.title('Distribuição de Publicações por Ano')
        plt.xlabel('Ano')
        plt.ylabel('Número de Publicações')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, 'year_distribution.png'))
        plt.close()
    
    print(f"Gráficos guardados em: {output_dir}")

def print_validation_report(results: Dict[str, Any]) -> None:
    """Exibe um relatório formatado no terminal."""
    print("=" * 60)
    print("RELATÓRIO DE VALIDAÇÃO DO DATASET")
    print("=" * 60)
    print(f"Arquivo: {results['file_path']}")
    
    if not results['is_valid']:
        print(f"❌ DATASET INVÁLIDO: {results.get('error', 'Erro desconhecido')}")
        return
    
    print(" Dataset carregado com sucesso")
    print("\n ESTATÍSTICAS:")
    for key, value in results['statistics'].items():
        if key != 'size_category':
            print(f"   {key.replace('_', ' ').title()}: {value}")
    
    print(f"\n CATEGORIA DE TAMANHO: {results['statistics']['size_category'].upper()}")
    print(f"💠 ESPARSIDADE: {results['statistics']['sparsity']:.6f}  (Densidade: {results['statistics']['density']:.6f})")
    
    if results['warnings']:
        print("\n  AVISOS:")
        for warning in results['warnings']:
            print(f"   • {warning}")
    else:
        print("\n Nenhum problema identificado")
    
    print("\n RECOMENDAÇÕES DE PARÂMETROS:")
    for key, value in results['recommendations'].items():
        print(f"   {key}: {value}")
    
    print("=" * 60)

# ============================================================
# MAIN – VALIDA MÚLTIPLOS DATASETS A PARTIR DO CONFIG VIA MyConfiguration
# ============================================================

def main():
    # Carregar configuração da fase DATASET (já contém os novos atributos)
    cfg = MyConfiguration.get_instance(ProjectPhase.DATASET)
    
    dataset_paths = cfg.path_03_dataset_list_to_validation
    output_json_path = cfg.path_03_dataset_statistics_json
    output_base_dir = cfg.dir_03_dataset_validation
    
    if not dataset_paths:
        raise ValueError("Nenhum dataset definido em path_03_dataset_list_to_validation (verifique a chave no config.ini, secção [PATH])")
    if not output_json_path:
        raise ValueError("Caminho do JSON não definido (path_03_dataset_statistics_json na secção [PATH])")
    if not output_base_dir:
        raise ValueError("Diretoria base para gráficos não definido (dir_03_dataset_validation na secção [PATH])")
    
    # Dicionário que irá para o JSON final
    all_stats = {
        "validation_date": pd.Timestamp.now().isoformat(),
        "datasets": []
    }
    
    # Processar cada dataset com índice
    for idx, ds_path in enumerate(dataset_paths, start=1):
        if not os.path.exists(ds_path):
            print(f"  Dataset não encontrado: {ds_path}")
            all_stats["datasets"].append({
                "file_path": ds_path,
                "error": "Ficheiro não encontrado",
                "is_valid": False
            })
            continue
        
        # Criar nome da subpasta: indice_nome_do_dataset (ex: 1_dataset_merpy)
        base_name = os.path.splitext(os.path.basename(ds_path))[0]
        folder_name = f"{idx}_{base_name}"
        graphs_dir = os.path.join(output_base_dir, folder_name)
        
        print(f"\n>>> A validar [{idx}/{len(dataset_paths)}]: {ds_path}")
        result = validate_dataset(ds_path, output_dir=graphs_dir, verbose=True)
        
        # Limpar resultado para JSON
        result_clean = {
            "file_path": result.get("file_path"),
            "is_valid": result.get("is_valid", False),
            "error": result.get("error"),
            "warnings": result.get("warnings", []),
            "statistics": result.get("statistics", {}),
            "recommendations": result.get("recommendations", {}),
            "graphs_directory": graphs_dir
        }
        all_stats["datasets"].append(result_clean)
    
    # Guardar JSON
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    
    print(f"\n Estatísticas consolidadas guardadas em: {output_json_path}")

if __name__ == "__main__":
    main()