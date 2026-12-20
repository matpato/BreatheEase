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
import os           #   Permite interagir com o sistema operacional (ficheiros, diretorias, etc.)

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas


# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

# -------------------------------------  PUBMED   ------------------------------------- #
from utils.u1_elt.utils_1_1_articles_extract_pubmed import extract_pubmed

# --------------------------------  SEMANTIC SCHOLAR  --------------------------------- #
from utils.u1_elt.utils_1_2_articles_extract_semantic_scholar import extract_semantic_scholar

# -------------------------------------  MEDRXIV  ------------------------------------- #
from utils.u1_elt.utils_1_3_articles_extract_medrxiv import extract_medrxiv


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Prepara a diretoria de saída para os ficheiros JSON.
    Args:
        cfg (MyConfiguration): Objeto de configuração do projeto
    Returns:
        str: Caminho completo da diretoria de output para ficheiros JSON
"""
def prepare_dir(cfg: MyConfiguration) -> str:
    log_and_print(cfg.path_log, "Preparar diretoria", "step")

    output_json_dir =   cfg.dir_01_elt_articles_json 

    #   Criar diretoria se não existir
    os.makedirs(output_json_dir, exist_ok=True) #   Diretoria para guardar ficheiros JSON
    
    message = f"Diretoria {output_json_dir} criada/verificada!"
    log_and_print(cfg.path_log, message, "normal")

    return output_json_dir


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main():
    start   =   datetime.now()

    #   Obter configurações
    config =   MyConfiguration.get_instance(ProjectPhase.ELT)

    #   Criar diretoria de logs
    os.makedirs(config.dir_info_elt, exist_ok=True)

    #   Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_elt_1_extract, start)
    path_log    =   config.path_log

    log_and_print(path_log, "FASE 01 ELT - Extração de Artigos", "title")
    
    #   Preparar diretoria
    prepare_dir(config)

    # Inicializar contadores
    pubmed_count = 0
    semantic_scholar_count = 0
    medrxiv_count = 0
    total_extracted = 0

    #   Extrair artigos da PubMed
    log_and_print(path_log, "Pesquisa PubMed", "action")
    pubmed_count = extract_pubmed(config)
    time.sleep(5)

    #   Extrair artigos da Semantic Scholar
    log_and_print(path_log, "Pesquisa Semantic Scholar", "action")
    semantic_scholar_count = extract_semantic_scholar(config)
    time.sleep(5)

    #   Extrair artigos da MedRxiv
    log_and_print(path_log, "Pesquisa MedRxiv", "action")
    medrxiv_count = extract_medrxiv(config)
    time.sleep(5)

    # Calcular total
    total_extracted = pubmed_count + semantic_scholar_count + medrxiv_count

    # Resumo da extração
    log_and_print(path_log, "Resumo da Extração", "step")
    log_and_print(path_log, f"PubMed: {pubmed_count} artigos", "info")
    log_and_print(path_log, f"Semantic Scholar: {semantic_scholar_count} artigos", "info")
    log_and_print(path_log, f"MedRxiv: {medrxiv_count} artigos", "info")
    log_and_print(path_log, f"TOTAL: {total_extracted} artigos", "success")

    # Guardar Metadados
    metadata = f'Run: python action_1_extract_articles.py \n \
        Data: {datetime.now()} \n  \
        Duração: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)

    


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()
