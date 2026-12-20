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
import os                   #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
import sys                  #   Fornece acesso a variáveis e funções do interpretador Python

#   Tipagem estática e padrões avançados
from typing import Optional #   Tipos para anotações estáticas e documentação

#   Parsers de configuração
import configparser     #   Permite ler, escrever e manipular ficheiros de configuração no formato INI

# ------------------------------------  DIRETORIAS  ----------------------------------- #
from utils.u0_system.utils_0_0_system import get_project_root_dir

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_print_info


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Constrir o caminho completo para um ficheiro na pasta config.
    Args:
        file_name (str): Nome do ficheiro de configuração.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        str: Caminho absoluto para o ficheiro na pasta config.
"""
def get_config_path(file_name: str) -> str:
    #   Obter diretoria da raiz do projeto
    project_root    =   get_project_root_dir()
    
    #   Obter caminho do ficheiro config.ini
    config_path =   os.path.join(project_root, "config", file_name)

    return config_path

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
"""
    Objetivo:
        Lê e carrega um ficheiro de configuração INI.
    Args:
        file_name (str): Nome do ficheiro de configuração a ser lido.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        configparser.ConfigParser: Objeto com as configurações carregadas.
"""
def read_config(file_name: str, log_path: Optional[str] = None) -> configparser.ConfigParser:
    #   Obter diretoria do ficheiro de configuração config.ini
    config_path =   get_config_path(file_name)

    #   Verificar se o ficheiro de configuração config.ini existe
    if not os.path.exists(config_path):
        error_message   =   f"Ficheiro config.ini não encontrado em {config_path}"
        if log_path:
            log_print_info(log_path, error_message, "error", display=True)
        else:
            print(f"ERRO: {error_message}")
        sys.exit()
    
    #   Carregar ficheiro de configuração config.ini
    loading_message = f"Carregando config.ini de: {config_path}"
    if log_path:
        log_print_info(log_path, loading_message, "info", display=True)
    else:
        print(loading_message)

    config      =   configparser.ConfigParser()

    #   Ler ficheiro de configuração config.ini
    config.read(config_path)

    success_message = f"Ficheiro de configuração {file_name} lido com sucesso!"
    if log_path:
        log_print_info(log_path, success_message, "success", display=True)
    else:
        print(success_message)

    return  config

"""
    Objetivo:
        Obtr lista de valores separados por vírgula do ficheiro de configuração.
    Args:
        config (configparser.ConfigParser): Objeto de configuração carregado.
        section (str): Nome da secção no ficheiro INI.
        list_name (str): Nome da chave que contém a lista.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        list[str]: Lista com os valores separados por vírgula.
"""
def get_list_from_config(config: configparser.ConfigParser, section: str, list_name: str, log_path: Optional[str] = None) -> list[str]:
    #   Verificar se a section existe no config.ini
    verify_section_config(config, section, log_path)

    #   Obter a lista do config.ini
    list    =   config.get(section, list_name).split(",")

    return list

"""
    Objetivo:
        Obter caminho completo de uma diretoria definida na configuração.
    Args:
        config (configparser.ConfigParser): Objeto de configuração carregado.
        dir_name (str): Nome da chave que contém o caminho da diretoria.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        str: Caminho absoluto da diretoria combinado com a raiz do projeto.
"""
def get_dir_from_config(config: configparser.ConfigParser, dir_name: str, log_path: Optional[str] = None) -> str:
    #   Verifica se a seção PATH existe antes de acessar
    verify_section_config(config, "PATH", log_path)

    #   Obter raiz do projeto
    project_root    =   get_project_root_dir()
    
    #   Obter diretoria desejada
    output_dir      =   os.path.join(project_root, config["PATH"][dir_name])

    return output_dir

"""
    Objetivo:
        Verificar se uma secção existe no ficheiro de configuração.
    Args:
        config (configparser.ConfigParser): Objeto de configuração carregado.
        section (str): Nome da secção a verificar.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
"""
def verify_section_config(config: configparser.ConfigParser, section: str, log_path: Optional[str] = None) -> None:
    #   Verifica se a seção existe antes de acessar
    if section not in config:
        error_message = f"A seção [{section}] não foi encontrada no config.ini"
        if log_path:
            log_print_info(log_path, error_message, "error", display=True)
        else:
            print(error_message)

        sys.exit()

"""
    Objetivo:
        Resolve um caminho relativo combinando-o com a raiz do projeto.
    Args:
        dir_path (str): Caminho relativo a ser resolvido.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        str: Caminho absoluto combinado com a raiz do projeto.
"""
def resolve_path(dir_path: str, log_path: Optional[str] = None) -> str:
    #   Obter raiz do projeto
    project_root    =   get_project_root_dir()
    
    #   Combinar com o caminho fornecido
    resolved_path   =   os.path.join(project_root, dir_path)
    
    return resolved_path

"""
    Objetivo:
        Obter lista de caminhos do ficheiro de configuração e resolve os caminhos de cada item.
    Args:
        config (configparser.ConfigParser): Objeto de configuração carregado.
        section (str): Nome da secção no ficheiro INI.
        list_name (str): Nome da chave que contém a lista de caminhos.
        log_path (str, optional): Caminho do ficheiro de log. Se fornecido, usa log_print_info.
    Returns:
        list[str]: Lista com os caminhos absolutos resolvidos.
"""
def get_script_list_from_config(config: configparser.ConfigParser, section: str, list_name: str, log_path: Optional[str] = None) -> list[str]:
    #   Obter a lista original usando a função existente
    original_list   =   get_list_from_config(config, section, list_name, log_path)
    
    #   Resolver o caminho para cada item na lista
    resolved_list   =   [resolve_path(item.strip()) for item in original_list]
    
    return resolved_list