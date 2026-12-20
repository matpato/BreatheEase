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


# ************************************************************************************* #
# ***********************************   IMPORT      *********************************** #
# ************************************************************************************* #
# ------------------------------------   PACOTES   ------------------------------------ #
#   Módulos padrão do sistema e manipulação do ambiente
import os                           #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
from collections import defaultdict #   Fornece dicionários com valores padrão pré-definidos para chaves inexistentes

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Serialização e formatos de dados estruturados
import json #   Permite codificar e decodificar dados no formato JSON (JavaScript Object Notation)

#   Estruturas de dados avançadas
import pandas as pd #   Biblioteca poderosa para manipulação e análise de dados com estruturas DataFrame/Series

#   Tipagem estática e padrões avançados
from typing import (            #   Tipos para anotações estáticas e documentação:
    Dict, List, Set, Tuple,     #   - Estruturas de dados tipadas
)

# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ---------------------------------------  CSV  --------------------------------------- #
"""
    Objetivo:
        Carrega dados de um arquivo CSV, remove duplicatas e cria mapeamento de registros únicos.
    Args:
        path_log (str): Caminho para o arquivo de log.
        csv_path (str): Caminho para o arquivo CSV de entrada.
    Returns:
        Tuple[Dict[Tuple[str, str, str], Set[str]], pd.DataFrame]: 
            - Dicionário com chaves únicas (Título, Autores, Resumo) mapeando para IDs
            - DataFrame deduplicado resultante
"""
def load_csv_data(path_log: str, csv_path: str) -> Tuple[Dict[Tuple[str, str, str], Set[str]], pd.DataFrame]: 
    #   Garantir que estamos trabalhando com dados limpos
    df      =   remove_duplicate_entries_in_csv(path_log, csv_path)

    records =   defaultdict(set)
    for _, row in df.iterrows():
        unique_key  =   (row["Título"].strip(), row["Autores (com e-mails)"].strip(), row["Resumo"].strip())
        records[unique_key].add(row["ID"])

    return records, df

"""
    Objetivo:
        Remove registros duplicados em arquivo CSV baseado no par (ID, Fonte), mantendo a entrada mais recente.
    Args:
        path_log (str): Caminho para o arquivo de log.
        csv_path (str): Caminho para o arquivo CSV a ser processado.
    Returns:
        pd.DataFrame: DataFrame resultante após deduplicação.
"""
def remove_duplicate_entries_in_csv(path_log: str, csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        message_error =   f"Arquivo CSV {csv_path} não encontrado!"
        log_and_print(path_log, message_error, "error")
        return pd.DataFrame()

    df                          =   pd.read_csv(csv_path, dtype=str).fillna("")
    df["Data de Publicação"]    =   pd.to_datetime(df["Data de Publicação"], errors='coerce')
    
    #   Ordenar por Data de Publicação, mantendo a mais recente
    df_sorted       =   df.sort_values(by="Data de Publicação", ascending=False)
    df_deduplicated =   df_sorted.drop_duplicates(subset=["ID", "Fonte"], keep="first")

    #   Salvar CSV atualizado
    df_deduplicated.to_csv(csv_path, index=False)
    message =   f"{len(df) - len(df_deduplicated)} registros duplicados foram removidos do CSV!"
    log_and_print(path_log, message, "info")
    
    return df_deduplicated

"""
    Objetivo:
        Atualiza arquivo CSV removendo registros correspondentes aos IDs dos arquivos JSON removidos fornecidos.
    Args:
        path_log (str): Caminho para o arquivo de log.
        csv_path (str): Caminho para o arquivo CSV a ser atualizado.
        removed_ids (List[str]): Lista de IDs a serem removidos do CSV.
    Returns:
        None
"""
def update_csv_file(path_log: str, csv_path: str, removed_ids: List[str]) -> None:
    if not os.path.exists(csv_path):
        message_error   =   f"Arquivo CSV {csv_path} não encontrado!"
        log_and_print(path_log, message_error, "error")
        return

    df          =   pd.read_csv(csv_path, dtype=str).fillna("")

    # Filtrar linhas que não tenham IDs removidos
    df_filtered =   df[~df["ID"].isin(removed_ids)]

    # Salvar CSV atualizado
    df_filtered.to_csv(csv_path, index=False)
    
    message =   f"{len(removed_ids)} registros foram removidos do CSV!"
    log_and_print(path_log, message, "info")

# ---------------------------------------  JSON  -------------------------------------- #
"""
    Objetivo:
        Remove arquivos JSON duplicados baseados em conteúdo chave (Título, Autores, Resumo).
    Args:
        path_log (str): Caminho para o arquivo de log.
        json_dir (str): Diretoria contendo os arquivos JSON.
        csv_records (Dict[Tuple[str, str, str], Set[str]]): Dicionário de registros do CSV para referência.
    Returns:
        List[str]: IDs dos arquivos JSON removidos (sem extensão .json)
"""
def remove_duplicate_json_files(path_log: str, json_dir: str, csv_records: Dict[Tuple[str, str, str], Set[str]]) -> List[str]:
    if not os.path.exists(json_dir):
        message_error   =   f"Diretoria JSON {json_dir} não encontrado!"
        log_and_print(path_log, message_error, "error")
        return []
    
    json_files      =   os.listdir(json_dir)
    json_records    =   defaultdict(set)

    #   Criar um mapeamento do conteúdo dos JSONs
    for json_file in json_files:
        json_path   =   os.path.join(json_dir, json_file)

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data    =   json.load(f)

            # Criar chave única baseada no conteúdo (Título, Autores e Resumo)
            title       =   data["metadata"].get("title", "").strip()
            authors     =   ", ".join([f"{a['first']} {a['last']}" for a in data["metadata"].get("authors", [])]).strip()
            abstract    =   data.get("abstract", [{"text": ""}])[0]["text"].strip()

            unique_key  =   (title, authors, abstract)
            json_records[unique_key].add(json_path)

        except Exception as e:
            message_exception   =   f"Erro ao processar {json_file}: {e}"
            log_and_print(path_log, message_exception, "error")

    # Identificar e remover duplicatas
    removed_files   =   []
    for key, paths in json_records.items():
        #   Se houver mais de um arquivo JSON com o mesmo conteúdo
        if len(paths) > 1:  
            #   Converter para lista
            paths           =   list(paths)  
            #   Manter o primeiro e remover os demais
            paths_to_remove =   paths[1:]  

            for path in paths_to_remove:
                os.remove(path)
                removed_files.append(os.path.basename(path).replace(".json", ""))  # Apenas o ID do PubMed

    message =   f"{len(removed_files)} arquivos JSON duplicados foram removidos!"
    log_and_print(path_log, message, "info")
    return removed_files


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
"""
    Orquestra o processo completo de remoção de duplicatas em CSV e JSON,
    atualizando ambos os formatos de forma consistente.
"""
def main() -> None:
    start   =   datetime.now()

    #   Obter configurações
    config =   MyConfiguration.get_instance(ProjectPhase.ELT)
    
    #   Criar diretoria de logs
    os.makedirs(config.dir_info_elt, exist_ok=True)

    #   Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_elt_2_duplicated, start)
    path_log    =   config.path_log

    log_and_print(path_log, "Remoção de Duplicados", "action")

    log_and_print(path_log, "Iniciando processo de remoção", "step")
    #   Remover duplicatas no CSV primeiro
    csv_records, df =   load_csv_data(path_log, config.path_01_elt_articles_csv_file)

    #   Remover arquivos JSON duplicados com base no CSV
    removed_ids     =   remove_duplicate_json_files(path_log, config.dir_01_elt_articles_json, csv_records)

    #   Atualizar o CSV para remover registros dos JSONs deletados
    if removed_ids:
        update_csv_file(path_log, config.path_01_elt_articles_csv_file, removed_ids)

    log_and_print(path_log, "Processo de remoção de duplicados concluído!", "success")

    # Guardar Metadados
    metadata = f'Run: python action_2_remove_duplicated.py \n\
        Date: {datetime.now()} \n\
        Duration: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()