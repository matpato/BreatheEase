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
import os   #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente

#   Serialização e formatos de dados estruturados
import json #   Permite codificar e decodificar dados no formato JSON (JavaScript Object Notation)
import csv  #   Permite ler e escrever ficheiros no formato CSV (valores separados por vírgulas)

#   Tipagem estática e padrões avançados
from typing import Any, List    #   Tipos para anotações estáticas e documentação

# ------------------------------------  DIRETORIAS  ----------------------------------- #
from utils.u0_system.utils_0_0_system import get_project_root_dir


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# --------------------------------------  SAVE   -------------------------------------- #
"""
    Objetivo:
        Guarda os dados de um artigo num arquivo JSON.
    Args:
        json_dir (str): Diretoria de destino para o arquivo JSON
        id (str): Identificador único do artigo (usado no nome do arquivo)
        article_data (dict): Dados do artigo a serem serializados
"""
def save_json_file(json_dir: str, id: str, article_data: dict) -> None:
    json_file = os.path.join(json_dir, f"{id}.json")
    with open(json_file, "w", encoding="utf-8") as json_f:
        json.dump(article_data, json_f, indent=4, ensure_ascii=False)

"""
    Objetivo:
        Guarda os detalhes dos artigos num arquivo CSV.
    Args:
        output_csv (str): Caminho completo para o arquivo CSV de saída
        articles (List[List[Any]]): Lista de artigos onde cada artigo é uma lista 
            contendo os campos na ordem:
            [ID, Fonte, Título, Autores, Resumo, Jornal, Data, Idioma]
"""
def save_csv_file(output_csv: str, articles: List[List[Any]]) -> None:
# def save_csv_file(config, articles):
    #   Obter raiz do projeto
    project_root    =   get_project_root_dir()

    #   Obter caminho para o ficheiro CSV
    #output_csv      =   os.path.join(project_root, config["PATH"]["articles_csv_file"])

    #   Guardar os detalhes dos artigos
    if articles:
        #   Verificar se o CSV já existe
        file_exists =   os.path.isfile(output_csv)  
        
        with open(output_csv, mode="a", newline="", encoding="utf-8") as f:
            #   Preparar para escrever
            writer  =   csv.writer(f, quoting=csv.QUOTE_MINIMAL)

            #   Se o arquivo não existia antes, escreve o cabeçalho
            if not file_exists:
                writer.writerow(["ID", "Fonte", "Título", "Autores (com e-mails)", "Resumo", "Jornal", "Data de Publicação", "Idioma"])
            
            #   Escrever conteudo
            writer.writerows(articles)