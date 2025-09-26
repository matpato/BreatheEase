#########################################################################################
#                                                                                       #
#   @author:    Fábio Rainho                                                            #
#   @email:     a45330@alunos.isel.pt                                                   #
#   @date:      23 MAR 2025                                                             #
#   @version:   1.0                                                                     #
#                                                                                       #
#   ISEL                                                                                #
#                                                                                       #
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

    #   Extrair artigos da PubMed
    log_and_print(path_log, "Pesquisa PubMed", "action")
    extract_pubmed(config)
    time.sleep(5)

    #   Extrair artigos da Semantic Scholar
    log_and_print(path_log, "Pesquisa Semantic Scholar", "action")
    # extract_semantic_scholar(config)
    time.sleep(5)

    #   Extrair artigos da MedRxiv
    log_and_print(path_log, "Pesquisa MedRxiv", "action")
    # extract_medrxiv(config)
    time.sleep(5)

    # Guardar Metadados
    metadata = f'Run: python action_1_extract_articles.py \n \
        Date: {datetime.now()} \n  \
        Duration: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)

    


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()
