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
import sys  #   Fornece acesso a variáveis e funções do interpretador Python

#   Introspecção e metaprogramação
import inspect  #   Fornece ferramentas para inspecionar o código em tempo de execução


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Obtr diretoria raiz do projeto.
    Returns:
        str: Caminho absoluto para a diretoria raiz do projeto.
"""
def get_project_root_dir() -> str:
    #   Obter diretoria do script atual
    current_dir =   get_script_dir()

    while current_dir and not os.path.exists(os.path.join(current_dir, "src")):
        parent_dir  =   os.path.dirname(current_dir)

        if parent_dir == current_dir:   #   Se chegou ao topo sem encontrar "src"
            error_message   =   "Não foi possível encontrar a raiz do projeto!"    
            raise FileNotFoundError(error_message)
        
        current_dir = parent_dir

    return current_dir

"""
    Objetivo:
        Obter diretoria do script.
    Returns:
        str: Caminho absoluto da diretoria do script chamador.
"""
def get_script_dir() -> str:
    try:
        # caller_file =   inspect.stack()[1].filename
        caller_frame    =   inspect.stack()[1]
        #   Obter nome do ficheiro que chamou esta função
        caller_file     =   caller_frame.filename
        #   Obter diretoria do script
        script_dir      =   os.path.abspath(os.path.dirname(caller_file))
        return script_dir
    except Exception as e:
        # Fallback seguro
        return os.path.dirname(os.path.abspath(sys.argv[0]))

    
    

    
    
