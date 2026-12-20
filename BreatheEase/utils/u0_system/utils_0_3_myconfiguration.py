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
#   Manipulação de tempo e datas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Tipagem estática e padrões avançados
from typing import Dict             #   Tipos para anotações estáticas e documentação
from enum import Enum, auto         #   Enum permite criar enumeradores; auto atribui valores automaticamente às constantes do enumerador
from dataclasses import dataclass   #   Decorador para criar classes especializadas em armazenamento de dados com métodos automáticos
import os

#   Parsers de configuração
import configparser     #   Permite ler, escrever e manipular ficheiros de configuração no formato INI

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_init

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
from utils.u0_system.utils_0_2_config import (read_config, verify_section_config,
                                    get_dir_from_config, resolve_path,
                                    get_list_from_config, 
                                    get_script_list_from_config
)


# ************************************************************************************* #
# ***********************************    CLASSES    *********************************** #
# ************************************************************************************* #
""" 
    ENUMERAÇÃO DAS FASES DO PROJETO
"""
class ProjectPhase(Enum):
    APP             =   auto()  #   Fase principal da aplicação
    TEST            =   auto()  #   Fase de testes de sistema
    ELT             =   auto()  #   Fase de obtenção dos artigos
    NER             =   auto()  #   Fase de obtenção das entidades
    DATASET         =   auto()  #   Fase de criação do dataset
    KB              =   auto()  #   Fase de Knowledge Base
    EVALUATE        =   auto()  #   Fase de Recomendação
    CONTENTBASED    =   auto()  #   Fase de Sistema de Recomendação com Filtragem Baseada em Conteúdo
    COLLABORATIVE   =   auto()  #   Fase de Sistema de Recomendação com Filtragem Colaborativa

"""
CONFIGURAÇÕES DE INICIO DE CADA FASE DO PROJETO
"""
@dataclass
class PhaseConfig:
    id: str
    name: str
    description: str
    image_type: int  # 0 = pré-KB, 1 = pós-KB
    requirements: list[str]
    scripts: list[str]

    def is_pre_kb(self) -> bool:
        return self.image_type == 0
    
    def is_post_kb(self) -> bool:
        return self.image_type == 1
    
    def is_contentbased(self) -> bool:
        return self.image_type == 2
    
    def is_collaborative(self) -> bool:
        return self.image_type == 3
    
    

"""
    CONFIGURAÇÕES DE CADA FASE DO PROJETO
"""
class MyConfiguration:
    __instances: Dict[ProjectPhase, 'MyConfiguration'] = {}
    __raw_config: configparser.ConfigParser = None

    """
        Objetivo:
            Inicializa a configuração para uma fase específica do projeto.
        Args:
            phase (ProjectPhase): Fase do projeto para a qual carregar as configurações.
            config (configparser.ConfigParser): Objeto de configuração carregado do ficheiro INI.
    """
    def __init__(self, phase: ProjectPhase, config: configparser.ConfigParser) -> None:
        self.phase = phase
        self._init_common_config(config)

        #   APLICAÇÃO PRINCIPAL (RUN)
        if phase == ProjectPhase.APP:
            self._init_app_config(config)

        #   FASE DE TESTES DE SISTEMA
        elif phase == ProjectPhase.TEST:
            self._init_test_config(config)

        #   FASE ELT
        elif phase == ProjectPhase.ELT:
            self._init_elt_config(config)

        #   FASE NER
        elif phase == ProjectPhase.NER:
            self._init_ner_config(config)

        #   FASE DATASET
        elif phase == ProjectPhase.DATASET:
            self._init_dataset_config(config)

        #   FASE KB
        elif phase == ProjectPhase.KB:
            self._init_kb_config(config)

        #   FASE EVALUATE
        elif phase == ProjectPhase.EVALUATE:
            self._init_evaluate_config(config)

        #   FASE CONTENTBASED
        elif phase == ProjectPhase.CONTENTBASED:
            self._init_content_based_config(config)
        
        #   FASE COLLABORATIVE
        elif phase == ProjectPhase.COLLABORATIVE:
            self._init_collaborative_config(config)

    """
        Objetivo:
            Inicializa as configurações comuns a todas as fases do projeto.
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_common_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todos os dados
        self.dir_data           =   get_dir_from_config(config, "dir_data")
        #   Diretoria onde são guardados os resultados
        self.dir_results        =   get_dir_from_config(config, "dir_results")
        #   Diretoria onde são guardadas as blacklists e dados inuteis
        self.dir_blacklist      =   get_dir_from_config(config, "dir_blacklist")
        #   Diretoria onde são guardados os lexicos merpy
        self.dir_lexicon        =   get_dir_from_config(config, "dir_lexicon")
        #   Diretoria onde são guardadas as bases semanticas
        self.dir_semantic_bases =   get_dir_from_config(config, "dir_semantic_bases")
        
        #   Diretoria onde são guardados todos os dados inuteis
        self.dir_garbage        =   get_dir_from_config(config, "dir_garbage")
        
    """
        Objetivo:
            Inicializa as configurações específicas para a fase APP (aplicação principal).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_app_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_app   =   get_dir_from_config(config, "dir_info_app")        
        #   Caminho para o ficheiro de log
        self.path_log_app   =   get_dir_from_config(config, "path_log_app")
        
        #   Nome da imagem Docker para fases pré-KB (TEST, ELT, NER, DATASET)
        self.docker_image_pre_kb    =   config["DOCKER"].get("docker_image_pre_kb", "breatheease_scholar_pre_kb")
        
        #   Nome da imagem Docker para fases pós-KB (KB)
        self.docker_image_pos_kb    =   config["DOCKER"].get("docker_image_pos_kb", "breatheease_scholar_pos_kb")
        #   Nome do contêiner MySQL
        self.mysql_container        =   config["DOCKER"].get("mysql_container", "mysql-db")
        #   Nome da rede Docker para o MySQL
        self.mysql_network          =   config["DOCKER"].get("mysql_network", "ontology-network")
        #   Imagem Docker do MySQL a ser utilizada
        self.mysql_image            =   config["DOCKER"].get("mysql_image", "mysql:8.0")
        
        #   Nome da imagem Docker para fase CONTENTBASED
        self.docker_image_contentbased  =   config["DOCKER"].get("docker_image_contentbased", "breatheease_scholar_contentbased")

        #   Nome da imagem Docker para fase COLLABORATIVE
        self.docker_image_collaborative  =   config["DOCKER"].get("docker_image_collaborative", "breatheease_scholar_collaborative")
        
        
        #   Diretória do Dockerfile para imagem pré-KB
        self.dir_docker_pre_kb  =   get_dir_from_config(config, "dir_docker_pre_kb")
        #   Diretória do Dockerfile para imagem pós-KB
        self.dir_docker_pos_kb  =   get_dir_from_config(config, "dir_docker_pos_kb")
        #   Diretória do Dockerfile para imagem CONTENTBASED
        self.dir_docker_contentbased    =   get_dir_from_config(config, "dir_docker_contentbased")
        #   Diretória do Dockerfile para imagem COLLABORATIVE
        self.dir_docker_collaborative    =   get_dir_from_config(config, "dir_docker_collaborative")

        #   Configurações das fases
        self._init_phases_config(config)

    def _init_phases_config(self, config: configparser.ConfigParser) -> None:
        #   Configurações das fases
        self.phases =   {}

        #   Identificar fases pelas chaves do config.ini na seção MENU
        for key in config["MENU"]:
            if key.startswith("image_type_"):
                parts       =   key.split('_')
                phase_id    =   parts[2]
                phase_name  =   parts[3].upper()    #   Converter para maiúsculas
                
                #   Obter tipo de imagem
                image_type  =   int(config["MENU"][key])
                
                #   Obter descrição da fase
                desc_key    =   f"description_{phase_id}_{parts[3]}"
                description =   config["MENU"].get(desc_key, "")

                #   Construir chaves para requerimentos
                req_key         =   f"path_list_requirements_{phase_id}_{parts[3]}"
                requirements    =   get_script_list_from_config(config, "MENU", req_key)
                
                #   Construir chaves para scripts
                scripts_key =   f"path_list_scripts_{phase_id}_{parts[3]}"
                scripts     =   get_script_list_from_config(config, "MENU", scripts_key)
                
                # Criar e armazenar configuração da fase
                self.phases[phase_id]   =   PhaseConfig(
                    id=phase_id,
                    name=phase_name,
                    description=description,
                    image_type=image_type,
                    requirements=requirements,
                    scripts=scripts
                )

    """
        Objetivo:
            Inicializa as configurações específicas para a fase TEST (testes).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_test_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados os testes
        self.dir_0_test         =   get_dir_from_config(config, "dir_0_test")
        #   Caminho para o ficheiro que guarda os packages
        self.path_test_package  =   get_dir_from_config(config, "path_test_package")
    
    """
        Objetivo:
            Inicializa as configurações específicas para a fase ELT (Extract, Load, Transform).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_elt_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_elt   =   get_dir_from_config(config, "dir_info_elt")        
        #   Caminho para o ficheiro de log
        self.path_log_elt   =   get_dir_from_config(config, "path_log_elt")
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_elt_1_extract   =   get_dir_from_config(config, "path_log_elt_1_extract")
        #   Caminho para o ficheiro de log da ação 2
        self.path_log_elt_2_duplicated   =   get_dir_from_config(config, "path_log_elt_2_duplicated")
        #   Caminho para o ficheiro de log da ação 3
        self.path_log_elt_3_invalid   =   get_dir_from_config(config, "path_log_elt_3_invalid")
        #   Caminho para o ficheiro de log da ação 4
        self.path_log_elt_4_validate = get_dir_from_config(config, "path_log_elt_4_validate")

        #   Diretoria onde são guardados os ficheiros JSON referentes aos artigos recolhidos
        self.dir_01_elt_articles_json       =   get_dir_from_config(config, "dir_01_elt_articles_json") 
        #   Caminho do ficheiro CSV referente aos artigos recolhidos
        self.path_01_elt_articles_csv_file  =   get_dir_from_config(config, "path_01_elt_articles_csv_file")

        #   Diretoria onde são guardados os ficheiros JSON referentes aos artigos inválidos recolhidos
        self.dir_01_elt_articles_json_invalid       =   get_dir_from_config(config, "dir_01_elt_articles_json_invalid")
        #   Caminho do ficheiro CSV referente aos artigos inválidos recolhidos
        self.path_01_elt_articles_csv_file_invalid  =   get_dir_from_config(config, "path_01_elt_articles_csv_file_invalid")

        #   Caminho do ficheiro CSV de artigos por autor (user_articles)
        self.path_01_elt_user_articles_csv_file = get_dir_from_config(config, "path_01_elt_user_articles_csv_file")

        # ---------------------------------------  ALL  --------------------------------------- #
        #   Obter palavras-chave
        self.keywords = [kw.strip() for kw in get_list_from_config(config, "SEARCH", "keywords")]
        #   Obter data inicial
        self.start_date = config["SEARCH"].get("start_date", "").strip()
        #   Obter data final
        self.end_date = config["SEARCH"].get("end_date", "").strip()
        
        # -------------------------------------  PUBMED   ------------------------------------- #
        #   Verificar se a secção EMAIL existe antes de aceder
        verify_section_config(config, "EMAIL")
        #   Obter email
        self.email = config["EMAIL"].get("email", "").strip()
        #   Obter limite máximo de artigos 
        self.article_limit_pubmed = int(config["SEARCH"]["article_limit_pubmed"])
        
        # --------------------------------  SEMANTIC SCHOLAR  --------------------------------- #
        #   Número máximo de artigos a recolher da Semantic Scholar
        self.article_limit_semantic_scholar = int(config["SEARCH"]["article_limit_semantic_scholar"])
        #   Modo de recolha Semantic Scholar (0 = não ajusta o limite de artigos, 1 = ajusta o limite de artigos)
        self.semantic_scholar_modo = int(config["SEARCH"]["semantic_scholar_modo"])

        # -------------------------------------  MEDRXIV  ------------------------------------- #
        #   Número de dias dos subintervalos
        self.medrxiv_days = int(config["SEARCH"]["medrxiv_days"])
        #   Modo de recolha da MedRxiv (0 = não obter email, 1 = obter email)
        self.medrxiv_modo = int(config["SEARCH"]["medrxiv_modo"])

        # -------------------------------------  INVALID  ------------------------------------- #
        #   Verificar se a seção LANG existe antes de acessar
        verify_section_config(config, "LANG")
        #   Obtender idiomas aceites
        self.allowed_languages   =   [lang.strip() for lang in config["LANG"]["allowed_languages"].split(",")]
        
        #   Verificar se a seção LANG existe antes de acessar
        verify_section_config(config, "FILTER")
        #   Obter termos de exclusão
        self.exclusion_terms = []
        if "FILTER" in config and "exclusion_terms" in config["FILTER"]:
            self.exclusion_terms = [term.strip().lower() for term in config["FILTER"]["exclusion_terms"].split(",")]

    """
        Objetivo:
            Inicializa as configurações específicas para a fase NER (Named Entity Recognition).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_ner_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_ner           =   get_dir_from_config(config, "dir_info_ner")        
        #   Caminho para o ficheiro de log
        self.path_log_ner           =   get_dir_from_config(config, "path_log_ner")        
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_ner_1_stanza  =   get_dir_from_config(config, "path_log_ner_1_stanza")        
        #   Caminho para o ficheiro de log da ação 2
        self.path_log_ner_2_merpy   =   get_dir_from_config(config, "path_log_ner_2_merpy")        

        #   Diretoria onde são guardados os ficheiros JSON referentes aos artigos recolhidos
        self.dir_01_elt_articles_json       =   get_dir_from_config(config, "dir_01_elt_articles_json") 
        
        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas
        self.dir_02_ner_entities_json       =   get_dir_from_config(config, "dir_02_ner_entities_json")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas
        self.path_02_ner_entities_csv_file   =   get_dir_from_config(config, "path_02_ner_entities_csv_file")        

        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas Stanza
        self.dir_02_ner_entities_json_stanza        =   get_dir_from_config(config, "dir_02_ner_entities_json_stanza")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas Stanza
        self.path_02_ner_entities_csv_file_stanza    =   get_dir_from_config(config, "path_02_ner_entities_csv_file_stanza")        

        #   Diretoria onde são guardados os ficheiros referentes ás entidades recolhidas Merpy
        self.dir_02_ner_entities_merpy     =   get_dir_from_config(config, "dir_02_ner_entities_merpy")
        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas Merpy
        self.dir_02_ner_entities_json_merpy     =   get_dir_from_config(config, "dir_02_ner_entities_json_merpy")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas Merpy
        self.path_02_ner_entities_csv_file_merpy =   get_dir_from_config(config, "path_02_ner_entities_csv_file_merpy")        

        #   Diretoria onde são guardados todos os dados inuteis
        self.dir_02_ner_entities_json_blacklist =   get_dir_from_config(config, "dir_02_ner_entities_json_blacklist")        

        #   Ontologias Merpy ativas
        self.active_lexicons    =   [item.strip() for item in get_list_from_config(config, "ONTO", "active_lexicons")]

        #   Diretoria onde são guardadas as blacklists de entidades para a fase NER
        self.dir_02_ner_blacklist_entities = get_dir_from_config(config, "dir_02_ner_blacklist_entities")
        
    """
        Objetivo:
            Inicializa as configurações específicas para a fase DATASET (criação de datasets).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_dataset_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_dataset = get_dir_from_config(config, "dir_info_dataset")
        #   Caminho para o ficheiro de log
        self.path_log_dataset = get_dir_from_config(config, "path_log_dataset")

        #   Diretoria onde são guardados os ficheiros JSON referentes aos artigos recolhidos
        self.dir_01_elt_articles_json       =   get_dir_from_config(config, "dir_01_elt_articles_json") 
        #   Caminho do ficheiro CSV referente aos artigos recolhidos
        self.path_01_elt_articles_csv_file  =   get_dir_from_config(config, "path_01_elt_articles_csv_file")

        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas
        self.dir_02_ner_entities_json       =   get_dir_from_config(config, "dir_02_ner_entities_json")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas
        self.path_02_ner_entities_csv_file   =   get_dir_from_config(config, "path_02_ner_entities_csv_file")
        
        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas Stanza
        self.dir_02_ner_entities_json_stanza        =   get_dir_from_config(config, "dir_02_ner_entities_json_stanza")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas Stanza
        self.path_02_ner_entities_csv_file_stanza    =   get_dir_from_config(config, "path_02_ner_entities_csv_file_stanza")
        
        #   Diretoria onde são guardados os ficheiros JSON referentes ás entidades recolhidas Merpy
        self.dir_02_ner_entities_json_merpy     =   get_dir_from_config(config, "dir_02_ner_entities_json_merpy")        
        #   Caminho do ficheiro CSV referente ás entidades recolhidas Merpy
        self.path_02_ner_entities_csv_file_merpy =   get_dir_from_config(config, "path_02_ner_entities_csv_file_merpy")
        
        #   Ontologias Merpy ativas
        self.active_lexicons    =   [item.strip() for item in get_list_from_config(config, "ONTO", "active_lexicons")]
        
        #   Caminho para o ficheiro csv de dataset
        self.path_03_dataset_csv_file = get_dir_from_config(config, "path_03_dataset_csv_file")
        
        #   Caminho para o ficheiro de blacklist
        self.path_03_dataset_blacklist_file = get_dir_from_config(config, "path_03_dataset_blacklist_file")

        #   Caminho para o caminho de info
        self.path_03_dataset_info = get_dir_from_config(config, "path_03_dataset_info")

        #   Diretoria para os dataset separados por ontologia
        self.dir_03_dataset_separate = get_dir_from_config(config, "dir_03_dataset_separate")

        # Diretoria das blacklists de entidades
        self.dir_03_blacklist_entities = get_dir_from_config(config, "dir_03_blacklist_entities")
    
        # Caminhos do dataset MERPY e filtrado
        self.path_03_dataset_merpy_csv = get_dir_from_config(config, "path_03_dataset_merpy_csv")
        self.path_03_dataset_filtered_csv = get_dir_from_config(config, "path_03_dataset_filtered_csv")
        self.dir_03_dataset_filtered = get_dir_from_config(config, "dir_03_dataset_filtered")

        # Lê a lista de prefixos a remover (da seção LEXICON)
        self.lexicons_to_remove = [item.strip() for item in get_list_from_config(config, "LEXICON", "lexicons_to_remove")]
        # Lê se deve remover por léxico (default False)
        self.remove_lexicons = config["LEXICON"].getboolean("remove_lexicons", False)

        # Lista de caminhos dos datasets (usa a mesma lógica das listas de scripts)
        self.path_03_dataset_list_to_validation = get_script_list_from_config(config, "PATH", "path_03_dataset_list_to_validation")
        # Caminho para o ficheiro JSON de estatísticas
        self.path_03_dataset_statistics_json = get_dir_from_config(config, "path_03_dataset_statistics_json")
        # Diretoria base para os gráficos de validação
        self.dir_03_dataset_validation = get_dir_from_config(config, "dir_03_dataset_validation")



    """
        Objetivo:
            Inicializa as configurações específicas para a fase KB (Knowledge Base).
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_kb_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_kb                =   get_dir_from_config(config, "dir_info_kb")
        #   Caminho para o ficheiro de log
        self.path_log_kb                =   get_dir_from_config(config, "path_log_kb")
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_kb_1_calculate    =   get_dir_from_config(config, "path_log_kb_1_calculate")
        #   Caminho para o ficheiro de log da ação 2
        self.path_log_kb_2_normalize    =   get_dir_from_config(config, "path_log_kb_2_normalize")
        #   Caminho para o ficheiro de log da ação 3
        self.path_log_kb_3_create       =   get_dir_from_config(config, "path_log_kb_3_create")
        #   Caminho para o ficheiro de log da ação 4
        self.path_log_kb_4_backup       =   get_dir_from_config(config, "path_log_kb_4_backup")
        #   Caminho para o ficheiro de log da ação 4 - similaridade estrutural
        self.path_log_kb_4_structural   =   get_dir_from_config(config, "path_log_kb_4_structural")
        
        #   Caminho para o caminho de info
        self.path_04_kb_info    =   get_dir_from_config(config, "path_04_kb_info")

        #   Caminho para o ficheiro csv de dataset de entrada
        self.path_04_kb_dataset_csv_file    =   get_dir_from_config(config, "path_04_kb_dataset_csv_file")

        #   Ontologias Merpy ativas
        verify_section_config(config, "ONTO")
        self.active_lexicons    =   [item.strip() for item in get_list_from_config(config, "ONTO", "active_lexicons")]
        
        #   Caminhos para as ontologias OWL
        self.path_owl_doid  =   get_dir_from_config(config, "path_owl_doid")
        self.path_owl_hp    =   get_dir_from_config(config, "path_owl_hp")
        self.path_owl_go    =   get_dir_from_config(config, "path_owl_go")
        self.path_owl_chebi =   get_dir_from_config(config, "path_owl_chebi")

        #   Caminhos para as bases de dados semânticas
        self.path_db_doid   =   get_dir_from_config(config, "path_db_doid")
        self.path_db_hp     =   get_dir_from_config(config, "path_db_hp")
        self.path_db_go     =   get_dir_from_config(config, "path_db_go")
        self.path_db_chebi  =   get_dir_from_config(config, "path_db_chebi")

        #   Caminho para o dataset de resultado
        self.path_04_kb_similarity_csv_file =   get_dir_from_config(config, "path_04_kb_similarity_csv_file")

        #   Configurações do MySQL
        verify_section_config(config, "DATABASE")
        self.host       =   config["DATABASE"].get("host", "localhost")
        self.user       =   config["DATABASE"].get("user", "root")
        self.password   =   config["DATABASE"].get("password", "")
        self.database   =   config["DATABASE"].get("database", "respiratory_similarities")
        self.tablename  =   config["DATABASE"].get("tablename", "similarity")

        verify_section_config(config, "KB")
        self.n          =   config["KB"].getfloat("n", 0.25)
        self.normalized =   config["KB"].getint("normalized", 1)

        self.use_dishin = config["KB"].getboolean("use_dishin", True)
        self.second_search = config["KB"].getboolean("second_search", True)

        self.dir_04_kb_dataset_temp =   get_dir_from_config(config, "dir_04_kb_dataset_temp")
        
        self.dir_04_kb_backup   =   get_dir_from_config(config, "dir_04_kb_backup")

        self.smiles_cache_path = get_dir_from_config(config, "smiles_cache_path")
        self.chebi_complete_path = get_dir_from_config(config, "chebi_complete_path")

    
    """
        Objetivo:
            Inicializa as configurações específicas para a fase EVALUATE.
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_evaluate_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_evaluate    =   get_dir_from_config(config, "dir_info_evaluate")
        #   Caminho para o ficheiro de log
        self.path_log_evaluate    =   get_dir_from_config(config, "path_log_evaluate")
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_evaluate_1_statistics    =   get_dir_from_config(config, "path_log_evaluate_1_statistics")

        #   Caminho para o ficheiro csv de dataset de entrada
        self.path_05_evaluate_dataset_csv_file_merpy    =   get_dir_from_config(config, "path_05_evaluate_dataset_csv_file_merpy")
        
        #   Ontologias Merpy ativas
        verify_section_config(config, "ONTO")
        self.active_lexicons    =   [item.strip() for item in get_list_from_config(config, "ONTO", "active_lexicons")]
        
        self.dir_05_evaluate_plots_statistics   =   get_dir_from_config(config, "dir_05_evaluate_plots_statistics")
        pass
    

    """
        Objetivo:
            Inicializa as configurações específicas para a fase CONTENTBASED.
        Args:
            config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_content_based_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_contentbased          =   get_dir_from_config(config, "dir_info_contentbased")
        #   Caminho para o ficheiro de log
        self.path_log_contentbased          =   get_dir_from_config(config, "path_log_contentbased")
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_contentbased_1_main   =   get_dir_from_config(config, "path_log_contentbased_1_main")

        #   Caminho para o ficheiro csv de artigos
        self.path_05_contentbased_articles_csv_file =   get_dir_from_config(config, "path_05_contentbased_articles_csv_file")
        #   Caminho para o ficheiro de recomendações
        self.path_05_contentbased_recommendations_csv_file    =   get_dir_from_config(config, "path_05_contentbased_recommendations_csv_file")
        #   Caminho para o ficheiro de métricas
        self.path_05_contentbased_metrics_json_file    =   get_dir_from_config(config, "path_05_contentbased_metrics_json_file")
        #   Caminho para o ficheiro de performance
        self.path_05_contentbased_performance_json_file =   get_dir_from_config(config, "path_05_contentbased_performance_json_file")
        #   Caminho para o ficheiro de cache
        self.dir_05_contentbased_cache    =   get_dir_from_config(config, "dir_05_contentbased_cache")

        #   Configurações dO Docker
        self.memory_limit   =   config["DOCKER"].get("memory_limit", "4g")
        self.cpus           =   int(config["DOCKER"].get("cpus", "2"))

        #   Configurações de Amostragem
        verify_section_config(config, "CONTENTBASED")
        self.sample_size    =   float(config["CONTENTBASED"].get("sample_size", "1.0"))
        self.max_features   =   int(config["CONTENTBASED"].get("max_features", "10000"))

        #   Configurações de Modelo
        self.min_df         =   int(config["CONTENTBASED"].get("min_df", "2"))
        self.max_df         =   float(config["CONTENTBASED"].get("max_df", "0.85"))
        self.ngram_range    =   tuple(map(int, config["CONTENTBASED"].get("ngram_range", "1,3").split(',')))

        #   Configurações de Recomendação
        self.target_source              =   config["CONTENTBASED"].get("target_source", "input")
        self.target_articles            =   [article.strip() for article in config["CONTENTBASED"].get("target_articles", "Acute Bronchitis").split(',')]
        self.random_target_count        =   int(config["CONTENTBASED"].get("random_target_count", "10"))
        self.top_k                      =   int(config["CONTENTBASED"].get("top_k", "5"))
        self.similarity_threshold       =   float(config["CONTENTBASED"].get("similarity_threshold", "0.1"))
        self.combined_recommendations   =   config["CONTENTBASED"].getboolean("combined_recommendations", True)

        #   Configurações de Performance
        self.use_cache      =   config["CONTENTBASED"].getboolean("use_cache", True)
        self.use_parallel   =   config["CONTENTBASED"].getboolean("use_parallel", True)
        self.cache_ttl      =   int(config["CONTENTBASED"].get("cache_ttl", "86400"))

        #   Verificar se a seção LANG existe antes de acessar
        verify_section_config(config, "LANG")
        #   Obtender idiomas aceites
        self.allowed_languages   =   [lang.strip() for lang in config["LANG"]["allowed_languages"].split(",")]

    """
    Objetivo:
        Inicializa as configurações específicas para a fase COLLABORATIVE (Sistema de Recomendação Colaborativa).
    Args:
        config (configparser.ConfigParser): Objeto de configuração carregado.
    """
    def _init_collaborative_config(self, config: configparser.ConfigParser) -> None:
        #   Diretoria onde são guardados todas as informações da fase
        self.dir_info_collaborative = get_dir_from_config(config, "dir_info_collaborative")
        #   Caminho para o ficheiro de log
        self.path_log_collaborative = get_dir_from_config(config, "path_log_collaborative")
        #   Caminho para o ficheiro de log da ação 1
        self.path_log_collaborative_1_main = get_dir_from_config(config, "path_log_collaborative_1_main")

        #   Caminho para o dataset de interações Utilizador-Entidade
        self.path_06_collaborative_interactions_csv_file = get_dir_from_config(config, "path_06_collaborative_interactions_csv_file")

        #   Caminho para o dataset de dados após pré-processamento e limpeza
        self.path_06_collaborative_processed_data_csv_file = get_dir_from_config(config, "path_06_collaborative_processed_data_csv_file")
        #   Caminho para o conjunto de dados para treino dos modelos
        self.path_06_collaborative_train_csv_file = get_dir_from_config(config, "path_06_collaborative_train_csv_file")
        #   Caminho para o conjunto de dados para teste dos modelos
        self.path_06_collaborative_test_csv_file = get_dir_from_config(config, "path_06_collaborative_test_csv_file")

        #   Caminho para o ficheiro base para guardar modelos treinados
        self.path_06_collaborative_model = get_dir_from_config(config, "path_06_collaborative_model")
        
        #   Nome do ficheiro base sem extensão
        base_name, ext = os.path.splitext(os.path.basename(self.path_06_collaborative_model))
        #   Diretoria dos modelos
        self.dir_06_collaborative_model = os.path.dirname(self.path_06_collaborative_model)

        #   Diretoria bpr
        self.dir_06_collaborative_model_bpr = os.path.join(self.dir_06_collaborative_model, "BPR") 
        #   Caminho para o ficheiro que guarda modelo bpr
        self.path_06_collaborative_model_bpr = os.path.join(self.dir_06_collaborative_model_bpr, f"{base_name}_bpr{ext}")

        #   Diretoria wmf
        self.dir_06_collaborative_model_wmf = os.path.join(self.dir_06_collaborative_model, "WMF")
        #   Caminho para o ficheiro que guarda modelo wmf
        self.path_06_collaborative_model_wmf = os.path.join(self.dir_06_collaborative_model_wmf, f"{base_name}_wmf{ext}")

        #   Diretoria cdae
        self.dir_06_collaborative_model_cdae = os.path.join(self.dir_06_collaborative_model, "CDAE")
        #   Caminho para o ficheiro que guarda modelo cdae best
        self.path_06_collaborative_model_cdae_best = os.path.join(self.dir_06_collaborative_model_cdae, f"{base_name}_cdae_best.h5")
        #   Caminho para o ficheiro que guarda modelo cdae
        self.path_06_collaborative_model_cdae = os.path.join(self.dir_06_collaborative_model_cdae, f"{base_name}_cdae.h5")

        #   Baselines: MostPop (popularidade), Random e ItemKNN
        self.dir_06_collaborative_model_mostpop = os.path.join(self.dir_06_collaborative_model, "MostPop")
        self.path_06_collaborative_model_mostpop = os.path.join(self.dir_06_collaborative_model_mostpop, f"{base_name}_mostpop{ext}")
        self.dir_06_collaborative_model_random = os.path.join(self.dir_06_collaborative_model, "Random")
        self.path_06_collaborative_model_random = os.path.join(self.dir_06_collaborative_model_random, f"{base_name}_random{ext}")
        self.dir_06_collaborative_model_itemknn = os.path.join(self.dir_06_collaborative_model, "ItemKNN")
        self.path_06_collaborative_model_itemknn = os.path.join(self.dir_06_collaborative_model_itemknn, f"{base_name}_itemknn{ext}")

        #   Caminho para o ficheiro de scores de popularidade dos itens
        self.path_06_collaborative_popularity_csv_file = get_dir_from_config(config, "path_06_collaborative_popularity_csv_file")
        #   Caminho para o ficheiro de resultados da avaliação dos modelos
        self.path_06_collaborative_models_results_json_file = get_dir_from_config(config, "path_06_collaborative_models_results_json_file")

        #   Caminho para o ficheiro de mapeamento de IDs de utilizadores para índices
        self.path_06_collaborative_user_mapping = get_dir_from_config(config, "path_06_collaborative_user_mapping")
        #   Caminho para o ficheiro de mapeamento de IDs de itens para índices
        self.path_06_collaborative_item_mapping = get_dir_from_config(config, "path_06_collaborative_item_mapping")
        
        #   Caminho para o ficheiro de recomendações geradas
        self.path_06_collaborative_recommendations_json_file = get_dir_from_config(config, "path_06_collaborative_recommendations_json_file")

        #   Diretoria para gráficos e visualizações
        self.dir_06_collaborative_visualizations = get_dir_from_config(config, "dir_06_collaborative_visualizations")
        
        #   Caminho para o ficheiro de resultados da comparação entre modelos
        self.path_06_collaborative_models_comparison_json_file = get_dir_from_config(config, "path_06_collaborative_models_comparison_json_file")

        #   Diretoria para resultados do ensemble
        self.dir_06_collaborative_ensemble = get_dir_from_config(config, "dir_06_collaborative_ensemble")
        #   Pesos do ensemble (calculados na validação pelo comparator)
        self.path_06_collaborative_ensemble_weights_json_file = os.path.join(self.dir_06_collaborative_ensemble, "ensemble_weights.json")
        #   Resultados da avaliação das recomendações de artigos
        self.path_06_collaborative_article_evaluation_json_file = os.path.join(
            os.path.dirname(self.path_06_collaborative_models_comparison_json_file), "article_evaluation_results.json")

        #   Diretoria para backups
        self.dir_06_collaborative_backup = get_dir_from_config(config, "dir_06_collaborative_backup")

        # ----------------------------------    PARAMETERS    --------------------------------- #
        #   Proporção dos dados a ser usada para teste (1.0 = 100%)
        self.test_size = float(config["PARAMETERS"].get("test_size", "0.2"))
        #   Semente para reprodutibilidade de resultados aleatórios
        #   (a variável de ambiente COLLAB_RANDOM_STATE tem prioridade: usada pelo utils_6_15_multi_seed.py)
        self.random_state = int(os.environ.get("COLLAB_RANDOM_STATE", config["PARAMETERS"].get("random_state", "42")))
        #   Modo de produção: treinar com TODOS os dados (ver config.ini)
        self.final_fit = config["PARAMETERS"].getboolean("final_fit", False)
        
        #   Mínimo de interações para um utilizador ser considerado
        self.min_user_interactions = int(config["PARAMETERS"].get("min_user_interactions", "3"))
        #   Mínimo de interações para um item ser considerado
        self.min_item_interactions = int(config["PARAMETERS"].get("min_item_interactions", "2"))
        
        #   Método de divisão: 'temporal' (por tempo) ou 'random' (aleatório)
        self.split_method = config["PARAMETERS"].get("split_method", "temporal")

        self.year_group_size = int(config["PARAMETERS"].get("year_group_size", "3"))
        
        #   Grau de diversificação nas recomendações (0-1) 
        self.diversity_factor = float(config["PARAMETERS"].get("diversity_factor", "0.3"))

        #   Proporção de amostragem para datasets grandes (1.0 = 100%)
        self.data_sample_ratio = float(config["PARAMETERS"].get("data_sample_ratio", "0.15"))
        
        #   Ativar (true)/desativar (false) amostragem para grandes datasets
        self.use_sampling = config["PARAMETERS"].getboolean("use_sampling", True)
        
        #   Número máximo de interações por utilizador
        self.max_interactions_per_user = int(config["PARAMETERS"].get("max_interactions_per_user", "150"))
        #   Número máximo de utilizadores a considerar
        self.max_users = int(config["PARAMETERS"].get("max_users", "8000"))
        #   Número máximo de itens a considerar
        self.max_items = int(config["PARAMETERS"].get("max_items", "4000"))

        #   Tamanho do batch para geração de recomendações
        self.recommendation_batch_size = int(config["PARAMETERS"].get("recommendation_batch_size", "500"))
        #   Tamanho do batch para previsões
        self.prediction_batch_size = int(config["PARAMETERS"].get("prediction_batch_size", "512"))

        #   Ontologias Merpy ativas
        self.active_lexicons    =   [item.strip() for item in get_list_from_config(config, "PARAMETERS", "active_lexicons")]

        # ------------------------------------    MODEL    ------------------------------------ #
        #   BPR:    Dimensão dos fatores latentes (embeddings)
        self.bpr_factors = int(config["MODEL"].get("bpr_factors", "64"))
        #   BPR:    Número de iterações de treino
        self.bpr_iterations = int(config["MODEL"].get("bpr_iterations", "100"))
        #   BPR:    Taxa de aprendizagem do algoritmo
        self.bpr_learning_rate = float(config["MODEL"].get("bpr_learning_rate", "0.01"))
        #   BPR:    Termo de regularização para evitar overfitting
        self.bpr_reg = float(config["MODEL"].get("bpr_reg", "0.01"))
        #   BPR:    Tamanho do batch para treino
        self.bpr_batch_size = int(config["MODEL"].get("bpr_batch_size", "8000"))

        #   WMF:    Dimensão dos fatores latentes
        self.wmf_factors = int(config["MODEL"].get("wmf_factors", "64"))
        #   WMF:    Número de iterações ALS
        self.wmf_iterations = int(config["MODEL"].get("wmf_iterations", "25"))
        #   WMF:    Peso para confiança nas interações (transformação não-linear)
        self.wmf_alpha = float(config["MODEL"].get("wmf_alpha", "40"))
        #   WMF:    Termo de regularização
        self.wmf_reg = float(config["MODEL"].get("wmf_reg", "0.01"))
        #   WMF:    Tamanho do batch para treino
        self.wmf_batch_size = int(config["MODEL"].get("wmf_batch_size", "800"))
        #   WMF:    Regularização adicional
        self.wmf_additional_reg = float(config["MODEL"].get("wmf_additional_reg", "0.005"))
        #   WMF:    Aplicar log1p à contagem (rating) antes de calcular a confiança
        self.wmf_use_log1p = config["MODEL"].getboolean("wmf_use_log1p", True)

        #   CDAE:    Número de neurónios na camada oculta
        self.cdae_hidden_factors = int(config["MODEL"].get("cdae_hidden_factors", "128"))
        #   CDAE:    Nível de corrupção/dropout para denoising
        self.cdae_corruption_level = float(config["MODEL"].get("cdae_corruption_level", "0.3"))
        #   CDAE:    Taxa de aprendizagem (baixa para redes neuronais)
        self.cdae_learning_rate = float(config["MODEL"].get("cdae_learning_rate", "0.0005"))
        #   CDAE:    Taxa de regularização
        self.cdae_reg_rate = float(config["MODEL"].get("cdae_reg_rate", "0.001"))
        #   CDAE:    Número de épocas de treino
        self.cdae_epochs = int(config["MODEL"].get("cdae_epochs", "20"))
        #   CDAE:    Tamanho do batch para treino
        self.cdae_batch_size = int(config["MODEL"].get("cdae_batch_size", "64"))
        #   CDAE:    Taxa de dropout para regularização
        self.cdae_dropout_rate = float(config["MODEL"].get("cdae_dropout_rate", "0.2"))
        #   CDAE:    Paciência para early stopping (épocas sem melhoria)
        self.cdae_patience = int(config["MODEL"].get("cdae_patience", "5"))

        #   ItemKNN (baseline): número de vizinhos por item
        self.itemknn_neighbors = int(config["MODEL"].get("itemknn_neighbors", "100"))

        # ----------------------------------    EVALUATION    --------------------------------- #
        #   Número de itens a considerar nas métricas top-K
        self.evaluation_top_k = int(config["EVALUATION"].get("top_k", "10"))
        #   Métricas a calcular
        metrics_str = config["EVALUATION"].get("metrics", "precision,recall,ndcg,hit_ratio,coverage,diversity,novelty,serendipity,map,mrr")
        self.collaborative_metrics = [metric.strip() for metric in metrics_str.split(",")]
        #   Proporção de dados para validação (1.0 = 100%)
        self.validation_split = float(config["EVALUATION"].get("validation_split", "0.1"))
        #   Usar validação temporal em vez de aleatória
        self.use_temporal_validation = config["EVALUATION"].getboolean("use_temporal_validation", True)

        # --------------------------------    RECOMMENDATION    ------------------------------- #
        #   Número de recomendações a gerar por utilizador
        self.recommendation_top_k = int(config["RECOMMENDATION"].get("recommendation_top_k", "10"))
        #   Número de utilizadores para mostrar em amostras
        self.sample_users = int(config["RECOMMENDATION"].get("sample_users", "5"))
        #   Ativar diversificação de recomendações
        self.diversify = config["RECOMMENDATION"].getboolean("diversify", True)
        #   Score mínimo para considerar uma recomendação
        self.min_score_threshold = float(config["RECOMMENDATION"].get("min_score_threshold", "0.01"))
        #   Remover itens já interagidos das recomendações
        self.remove_seen_items = config["RECOMMENDATION"].getboolean("remove_seen_items", True)

        # -----------------------------------    ENSEMBLE    ---------------------------------- #
        #   Ativar/desativar sistema de ensemble
        self.enable_ensemble = config["ENSEMBLE"].getboolean("enable_ensemble", True)
        #   Método de normalização dos scores de cada modelo antes de combinar no ensemble:
        #   'minmax' (original) ou 'rank' (robusto a modelos com distribuições de scores
        #   muito diferentes em forma/escala)
        self.score_normalization = config["ENSEMBLE"].get("score_normalization", "minmax")

        # --------------------------------    COLLABORATIVE    -------------------------------- #
        self.scripts    =   self._get_collaborative_scripts(config)
        self.files      =   self._get_collaborative_files()

        self.path_01_elt_articles_csv_file  =   get_dir_from_config(config, "path_01_elt_articles_csv_file")
        self.path_02_ner_entities_csv_file_merpy =   get_dir_from_config(config, "path_02_ner_entities_csv_file_merpy")


    """
        Objetivo:
            Obtém a configuração do pipeline de scripts para a fase colaborativa.
        Returns:
            list: Lista de tuplas com (caminho_script, descrição, parâmetros_opcionais)
    """
    def _get_collaborative_scripts(self, config: configparser.ConfigParser) -> list:
        try:
            # Verificar se a seção existe
            if not config.has_section('COLLABORATIVE'):
                return self._get_collaborative_scripts_default()

            # Obter a string do pipeline
            pipeline_str    =   config.get('COLLABORATIVE', 'scripts', fallback='')

            if not pipeline_str:
                return self._get_collaborative_scripts_default()
            
            #   Parse da string do pipeline
            scripts =   []
            entries =   [entry.strip() for entry in pipeline_str.split(',') if entry.strip()]

            for entry in entries:
                parts   =   entry.split('::')
                if len(parts) >= 2:
                    script_path =   parts[0].strip()
                    description =   parts[1].strip()

                    #   Resolver caminho relativo
                    script_path =   resolve_path(script_path)

                    #   Adicionar parâmetros se existirem
                    if len(parts) > 2:
                        parameters  =   parts[2].strip()
                        scripts.append((script_path, description, parameters))
                    else:
                        scripts.append((script_path, description))
        
            return scripts
        
        except Exception as e:
            print(f"Erro ao ler pipeline do config: {e}")
            return self._get_collaborative_scripts_default()


    """
        Objetivo:
            Pipeline padrão caso não esteja configurado
    """
    def _get_collaborative_scripts_default(self) -> list:
        return [
            (resolve_path("utils/u6_collaborative/utils_6_0_data_processor.py"), "Processamento de Dados"),
            (resolve_path("utils/u6_collaborative/utils_6_1_train_test_split.py"), "Divisão Treino-Teste Temporal"),
            (resolve_path("utils/u6_collaborative/utils_6_2_model_bpr.py"), "Treino do Modelo BPR"),
            (resolve_path("utils/u6_collaborative/utils_6_3_model_wmf.py"), "Treino do Modelo WMF"),
            (resolve_path("utils/u6_collaborative/utils_6_4_model_cdae.py"), "Treino do Modelo CDAE"),
            (resolve_path("utils/u6_collaborative/utils_6_5_item_popularity.py"), "Cálculo de Popularidade e Baseline MostPop"),
            (resolve_path("utils/u6_collaborative/utils_6_13_baselines.py"), "Treino dos Baselines Random e ItemKNN"),
            (resolve_path("utils/u6_collaborative/utils_6_7_model_comparator.py"), "Comparação de Modelos"),
            (resolve_path("utils/u6_collaborative/utils_6_8_recommender.py"), "Recomendações do Modelo BPR", "BPR"),
            (resolve_path("utils/u6_collaborative/utils_6_8_recommender.py"), "Recomendações do Modelo WMF", "WMF"),
            (resolve_path("utils/u6_collaborative/utils_6_8_recommender.py"), "Recomendações do Modelo CDAE", "CDAE"),
            (resolve_path("utils/u6_collaborative/utils_6_8_recommender.py"), "Recomendações do Modelo MostPop", "MostPop"),
            (resolve_path("utils/u6_collaborative/utils_6_8_recommender.py"), "Recomendações do Modelo ItemKNN", "ItemKNN"),
            (resolve_path("utils/u6_collaborative/utils_6_9_ensemble_recommender.py"), "Recomendações Ensemble"),
            (resolve_path("utils/u6_collaborative/utils_6_10_visualize_results.py"), "Criação de Visualizações"),
            (resolve_path("utils/u6_collaborative/utils_6_11_article_recommender.py"), "Recomendações de Artigos"),
            (resolve_path("utils/u6_collaborative/utils_6_14_article_evaluator.py"), "Avaliação de Artigos"),
        ]

    """
        Objetivo:
            Lista de ficheiros importantes da fase collborative
    """
    def _get_collaborative_files(self) -> list:
        return [
            ("Dados processados", self.path_06_collaborative_processed_data_csv_file),
            ("Conjunto de treino", self.path_06_collaborative_train_csv_file),
            ("Conjunto de teste", self.path_06_collaborative_test_csv_file),
            ("Modelo BPR", self.path_06_collaborative_model_bpr),
            ("Modelo WMF", self.path_06_collaborative_model_wmf),
            ("Modelo CDAE (melhor)", self.path_06_collaborative_model_cdae_best),
            ("Modelo CDAE", self.path_06_collaborative_model_cdae),
            ("Modelo MostPop", self.path_06_collaborative_model_mostpop),
            ("Modelo Random", self.path_06_collaborative_model_random),
            ("Modelo ItemKNN", self.path_06_collaborative_model_itemknn),
            ("Pesos do ensemble", self.path_06_collaborative_ensemble_weights_json_file),
            ("Resultados comparação", self.path_06_collaborative_models_comparison_json_file),
            ("Recomendações BPR", os.path.join(self.dir_06_collaborative_model_bpr, "recommendations.json")),
            ("Recomendações WMF", os.path.join(self.dir_06_collaborative_model_wmf, "recommendations.json")),
            ("Recomendações CDAE", os.path.join(self.dir_06_collaborative_model_cdae, "recommendations.json")),
            ("Recomendações MostPop", os.path.join(self.dir_06_collaborative_model_mostpop, "recommendations.json")),
            ("Recomendações ItemKNN", os.path.join(self.dir_06_collaborative_model_itemknn, "recommendations.json")),
            ("Recomendações Ensemble", os.path.join(self.dir_06_collaborative_ensemble, "recommendations.json")),
            ("Avaliação de artigos", self.path_06_collaborative_article_evaluation_json_file),
        ]

    """
        Objetivo:
            Obtém a instância singleton da configuração para uma fase específica do projeto.
        Args:
            phase (ProjectPhase): Fase do projeto para a qual obter a configuração.
        Returns:
            MyConfiguration: Instância da configuração para a fase especificada.
    """
    @staticmethod
    def get_instance(phase: ProjectPhase) -> 'MyConfiguration':
        """Obtém a configuração para uma fase específica do projeto"""
        if phase not in MyConfiguration.__instances:
            # Primeiro carrega o arquivo de configuração cru
            config = MyConfiguration.get_raw_config()
            MyConfiguration.__instances[phase] = MyConfiguration(phase, config)
        
        return MyConfiguration.__instances[phase]

    """
        Objetivo:
            Obtém o objeto configparser bruto para acesso direto às secções.
        Returns:
            configparser.ConfigParser: Objeto de configuração carregado do ficheiro config.ini.
    """
    @staticmethod
    def get_raw_config() -> configparser.ConfigParser:
        """Retorna o configparser cru para acesso direto às seções"""
        if MyConfiguration.__raw_config is None:
            MyConfiguration.__raw_config = read_config('config.ini')
        return MyConfiguration.__raw_config

    """
    Objetivo:
        Define o caminho completo para o arquivo de log.
    Args:
        path (str): Caminho absoluto do arquivo de log.
    """
    def set_path_log(self, path: str) -> None:
        self.path_log   =   path

    """
    Objetivo:
        Define o caminho do log e inicializa o sistema de logging.
    Args:
        path (str): Caminho base para geração do arquivo de log.
        start_time (datetime): Timestamp de início para composição do nome do arquivo.
    """
    def set_path_log_and_init(self, path: str, start_time: datetime):
        self.path_log   =   log_init(path, start_time)

    """
    Objetivo:
        Define o timestamp
    """
    def set_timestamp(self, timestamp):
        self.timestamp  =   timestamp

