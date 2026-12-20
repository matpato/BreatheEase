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
import os       #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
import shutil   #   Oferece operações de alto nível em ficheiros (cópia, movimento, remoção)

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Serialização e formatos de dados estruturados
import json #   Permite codificar e decodificar dados no formato JSON (JavaScript Object Notation)

#   Estruturas de dados avançadas
import pandas as pd #   Biblioteca poderosa para manipulação e análise de dados com estruturas DataFrame/Series

#   Tipagem estática e padrões avançados
from typing import List             #   Tipos para anotações estáticas e documentação:

# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Prepara a diretoria de saída para os ficheiros JSON Inválidos.
    Args:
        cfg (MyConfiguration): Objeto de configuração do projeto
    Returns:
        str: Caminho completo da diretoria de output para ficheiros JSON
"""
def prepare_dir(cfg: MyConfiguration) -> str:
    log_and_print(cfg.path_log, "Preparar diretoria", "step")

    output_json_dir =   cfg.dir_01_elt_articles_json_invalid

    #   Criar diretoria se não existir
    os.makedirs(output_json_dir, exist_ok=True) #   Diretoria para guardar ficheiros JSON
    
    message = f"Diretoria {output_json_dir} criada/verificada!"
    log_and_print(cfg.path_log, message, "normal")

    return output_json_dir

# ---------------------------------------  JSON  -------------------------------------- #
"""
    Objetivo:
        Move arquivos JSON inválidos para diretoria específico e retorna IDs correspondentes.
    Args:
        path_log (str): Caminho para arquivo de log
        json_dir (str): Diretoria de origem dos JSONs
        invalid_dir (str): Diretoria de destino para inválidos
        allowed_languages (List[str]): Idiomas permitidos para validação
        exclusion_terms (List[str]): Termos proibidos para exclusão
    Returns:
        List[str]: IDs dos arquivos inválidos movidos
"""
def move_invalid_json_files(path_log: str, json_dir: str, invalid_dir: str, allowed_languages: List[str], exclusion_terms: List[str]) -> List[str]:
    
    invalid_files   =   []
    
    for json_file in os.listdir(json_dir):
        json_path   =   os.path.join(json_dir, json_file)

        if is_invalid_json(path_log, json_path, allowed_languages, exclusion_terms):
            shutil.move(json_path, os.path.join(invalid_dir, json_file))
            #   Remove a extensão para comparação com CSV
            invalid_files.append(json_file.replace(".json", ""))

    message =   f"{len(invalid_files)} arquivos JSON inválidos foram movidos para {invalid_dir}!"
    log_and_print(path_log, message, "normal")
    return invalid_files

"""
    Objetivo:
        Verifica validade de arquivo JSON conforme critérios pré-definidos:
            Sem título, autores ou resumo
            Idioma não está na lista permitida
            Contém termos de exclusão
    Args:
        path_log (str): Caminho para arquivo de log
        json_path (str): Localização completa do arquivo JSON
        allowed_languages (List[str]): Idiomas permitidos para validação
        exclusion_terms (List[str]): Termos proibidos para exclusão
    Returns:
        bool: True se inválido, False se válido
"""
def is_invalid_json(path_log: str, json_path: str, allowed_languages: List[str], exclusion_terms: List[str]) -> bool:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data    =   json.load(f)

        #   Verifica se há título, autores e resumo
        title       =   data.get("metadata", {}).get("title", "").strip()
        authors     =   data.get("metadata", {}).get("authors", [])
        abstract    =   data.get("abstract", [{"text": ""}])[0]["text"].strip()
        body_text   =   data.get("body_text", [{"text": ""}])[0]["text"].strip()

        #   Verifica o idioma
        language    =   data.get("metadata", {}).get("language", "").strip().lower()

        #   Se faltar título, autores ou resumo, o JSON é inválido
        if not title or not authors or not abstract:
            return True  

        # Se o idioma não estiver na lista permitida, o JSON é inválido
        if language and language not in allowed_languages:
            message_lenguage    =   f"JSON {os.path.basename(json_path)} removido (Idioma não permitido: {language})"
            log_and_print(path_log, message_lenguage, "normal")
            return True  

        # Se algum termo de exclusão estiver presente, o JSON é inválido
        if any(contains_exclusion_terms(text, exclusion_terms) for text in [title, abstract, body_text]):
            message_terms   =   f"JSON {os.path.basename(json_path)} removido (Contém termo de exclusão)"
            log_and_print(path_log, message_terms, "normal")
            return True  

    except Exception as e:
        message_exception   =   f"Erro ao ler {json_path}: {e}"
        log_and_print(path_log, message_exception, "error")
        return True  

    return False  

"""
    Objetivo:
        Verifica presença de termos proibidos em texto.
    Args:
        text (str): Texto para análise
        exclusion_terms (List[str]): Termos proibidos para detecção
    Returns:
        bool: True se contém termos proibidos, False caso contrário
"""
def contains_exclusion_terms(text: str, exclusion_terms: List[str]) -> bool:
    text_lower = text.lower()
    return any(term in text_lower for term in exclusion_terms)

# ---------------------------------------  CSV  --------------------------------------- #
"""
    Objetivo:
        Atualiza arquivo CSV principal movendo registros inválidos para CSV secundário.
    Args:
        path_log (str): Caminho para arquivo de log
        csv_path (str): Localização do CSV principal
        invalid_csv_path (str): Localização do CSV para inválidos
        invalid_ids (List[str]): IDs dos registros considerados inválidos
"""
def update_csv_files( path_log: str, csv_path: str, invalid_csv_path: str, invalid_ids: List[str]) -> None:
    if not os.path.exists(csv_path):
        message_error   =   f"Arquivo CSV {csv_path} não encontrado!"
        log_and_print(path_log, message_error, "error")
        return

    df  =   pd.read_csv(csv_path, dtype=str).fillna("")

    #   Filtrar registros inválidos
    df_invalid  =   df[df["ID"].isin(invalid_ids)]
    df_valid    =   df[~df["ID"].isin(invalid_ids)]

    #   Guardar os registos inválidos no CSV correspondente
    if not df_invalid.empty:
        if os.path.exists(invalid_csv_path):
            df_invalid.to_csv(invalid_csv_path, mode="a", header=False, index=False)    #   Append ao arquivo existente
        else:
            df_invalid.to_csv(invalid_csv_path, index=False)    #   Cria o arquivo se não existir

    #   Atualizar o CSV original removendo os inválidos
    df_valid.to_csv(csv_path, index=False)

    message =   f"{len(df_invalid)} registros movidos para {invalid_csv_path}!"
    log_and_print(path_log, message, "normal")


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
"""
    Objetivo:
        Orquestra processo completo de remoção de arquivos inválidos.
        - Identifica e move JSONs inválidos
        - Atualiza registros correspondentes no CSV
"""
def main() -> None:
    start   =   datetime.now()

    #   Obter configurações
    config =   MyConfiguration.get_instance(ProjectPhase.ELT)
    
    #   Criar diretoria de logs
    os.makedirs(config.dir_info_elt, exist_ok=True)

    #   Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_elt_3_invalid, start)
    path_log    =   config.path_log

    log_and_print(path_log, "Remoção de Inváidos", "action")

    #   Preparar diretoria
    prepare_dir(config)
    
    log_and_print(path_log, "Iniciando processo de remoção", "step")
    
    log_and_print(path_log, "Analisando arquivos JSON para remover inválidos...", "normal")
    #   Mover arquivos JSON inválidos
    invalid_ids =   move_invalid_json_files(path_log, config.dir_01_elt_articles_json, config.dir_01_elt_articles_json_invalid, config.allowed_languages, config.exclusion_terms)

    log_and_print(path_log, "Atualizando CSV...", "normal")
    #   Atualizar o CSV para mover os registros dos JSONs inválidos
    if invalid_ids:
        update_csv_files(path_log,
                         config.path_01_elt_articles_csv_file,
                         config.path_01_elt_articles_csv_file_invalid,
                         invalid_ids
        )

    log_and_print(path_log, "Processo de remoção de inválidos concluído!", "success")

    # Guardar Metadados
    metadata = f'Run: python action_3_remove_invalid.py \n\
        Date: {datetime.now()} \n\
        Duration: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()