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

#   Manipulação de tempo e datas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Estruturas de dados avançadas
import pandas as pd #   Biblioteca poderosa para manipulação e análise de dados com estruturas DataFrame/Series

#   Tipagem estática e padrões avançados
from typing import (    #   Tipos para anotações estáticas e documentação:
    Optional,           #   - Tipos genéricos e utilitários
    List, Tuple         #   - Estruturas de dados tipadas
)

#   Processamento de texto e linguagem
import re           #   Operações avançadas com expressões regulares
import unidecode    #   Normalização de texto: converte caracteres Unicode em equivalentes ASCII aproximados

# ------------------------------------ IMPRESSÃO ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  BLACKLIST  ------------------------------------ #
"""
    Objetivo:
        Obtém a lista de IDs de artigos na blacklist a partir de um arquivo.
    Args:
        file_path (str): Caminho completo para o arquivo de blacklist.
    Returns:
        List[str]: Lista de IDs de artigos bloqueados. Lista vazia se arquivo não existir.
"""
def get_blacklist(file_path: str) -> List[str]:
    #   Verifica existência do arquivo
    if not os.path.isfile(file_path):
        return []
    #   Lê todas as linhas do arquivo removendo espaços extras
    with open(file_path, 'r') as f:
        return [line.strip() for line in f.readlines()]
    
"""
    Objetivo:
        Adiciona um novo artigo à blacklist em arquivo persistente.
    Args:
        file_path (str): Caminho para o arquivo de blacklist.
        article_id (str): ID do artigo a ser bloqueado.
"""
def set_blacklist(file_path: str, article_id: str) -> None:
    #   Garante a criação da estrutura de diretórios
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    #   Adiciona o ID em nova linha
    with open(file_path, 'a') as f:
        f.write(f"{article_id}\n")

# --------------------------------------  SAVE   -------------------------------------- #
"""
    Objetivo:
        Salva um DataFrame em arquivo CSV com controle de formatação.
    Args:
        df (pd.DataFrame): Dados a serem persistidos.
        path (str): Local de armazenamento do arquivo.
        header (bool): Incluir cabeçalho das colunas.
        index (bool): Manter índice do DataFrame.
        sep (str): Separador de campos.
"""
def save_to_csv(df: pd.DataFrame, path: str, header=True, index=False, sep=','):
    #   Garante existência do diretório destino
    os.makedirs(os.path.dirname(path), exist_ok=True)
    #   Persiste dados em formato CSV
    df.to_csv(path, header=header, index=index, sep=sep)

"""
    Objetivo:
        Registra metadados de processamento em arquivo textual.
    Args:
        file_path (str): Local de armazenamento do arquivo.
        content (str): Informações a serem registradas.
"""
def save_metadata(file_path: str, content: str):
    #   Garante existência do diretório destino
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    #   Adiciona conteúdo com delimitador visual
    with open(file_path, 'a') as f:
        f.write(content)
        f.write("\n------------------------------------------------------\n")

# --------------------------------------  VERIFY  ------------------------------------- #
"""
    Objetivo:
        Normaliza e filtra nomes de autores segundo critérios de validade.
    Args:
        names (List[str]): Lista de nomes brutos para processamento.
    Returns:
        List[str]: Nomes válidos após normalização.
"""
def valid_names(names: List[str]) -> List[str]:
    valid   =   []
    for name in names:
        #   Remover acentos e caracteres especiais
        normalized  =   unidecode.unidecode(name)
        
        #   Verificar formato básico (pelo menos um espaço e caracteres alfabéticos)
        if (any(c.isalpha() for c in normalized) and 
            ' ' in normalized and
            all(c.isalpha() or c.isspace() or c in '.-' for c in normalized)):
            valid.append(normalized)
    
    return valid

"""
    Objetivo:
        Verifica se uma string possui características básicas de nome.
    Args:
        s (str): Texto para verificação.
    Returns:
        bool: True se atende aos critérios de nome válido.
"""
def has_space_and_alpha(s: str) -> bool:
    #   Verifica presença simultânea de letras e espaços
    return any(c.isalpha() for c in s) and any(c.isspace() for c in s)

"""
    Objetivo:
        Verifica formato inicial válido para nomes.
    Args:
        s (str): Texto para verificação.
    Returns:
        bool: True se começa com letra ou hífen.
"""
def has_dash_character(s: str) -> bool:
    #   Usa expressão regular para validação do primeiro caractere
    return bool(re.match(r"^[A-Za-z-]", s))

# -------------------------------------  EXTRACT  ------------------------------------- #
"""
    Objetivo:
        Extrai componentes de identificação a partir de URIs de entidades.
    Args:
        uri (str): Uniform Resource Identifier para processamento.
    Returns:
        Tuple[Optional[str], Optional[str]]: 
            [0] ID completo da entidade
            [1] Nome simplificado (None em caso de falha)
"""
def extract_entity_id_from_uri(uri: str) -> Tuple[Optional[str], Optional[str]]:
    #   Valida entrada
    if not uri or not isinstance(uri, str):
        return None, None
    
    try:
        #   Padrão comum em URIs de ontologia: http://purl.obolibrary.org/obo/DOID_3083
        #   Remove caracteres inválidos (aspas) nas extremidades
        uri         =   uri.strip('"\'')
        #   Divide URI em componentes
        parts       =   uri.split('/')
        entity_part =   parts[-1]
        
        #   Extrai ID conforme padrões conhecidos:
        if '_' in entity_part:
            #   Padrão OBO para URIs como DOID_3083
            return entity_part, entity_part.split('_', 1)[1].lower()
        elif '#' in entity_part:
            #   Padrão fragmento para URIs como http://example.com#entity
            return entity_part.split('#')[-1], entity_part.split('#')[-1].lower()
        else:
            #   Padrão genérico (último componente) para outros formatos, usar a última parte como ID
            return entity_part, entity_part.lower()
    except Exception:
        # Fallback para erros inesperados
        return None, None
    
"""
    Objetivo:
        Extrai ano de datas em múltiplos formatos.
    Args:
        date_str (Optional[str]): Representação textual de data.
    Returns:
        Optional[str]: Ano em formato YYYY ou None se inválido.
"""
def extract_year_from_date(date_str: Optional[str]) -> Optional[str]:
    #   Valida entrada
    if not date_str or not isinstance(date_str, str):
        return None

    #   Primeiro tentar extrair diretamente o ano (formato YYYY) por regex
    year_match  =   re.search(r'\b(19|20)\d{2}\b', date_str)
    if year_match:
        return year_match.group(0)
    
    #   Tentar formatos conhecidos
    date_formats    =   [
        '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d',
        '%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y',
        '%m-%d-%Y', '%m/%d/%Y', '%m.%d.%Y',
        '%Y', '%b %d, %Y', '%B %d, %Y'
    ]
    
    for fmt in date_formats:
        try:
            #   Tenta converter com formato atual
            dt  =   datetime.strptime(date_str.strip(), fmt)
            return str(dt.year)
        except ValueError:
            #   Falha silenciosa para tentar próximo formato
            continue
    
    #   Retorno para datas não reconhecidas
    return None

# -------------------------------------  DATASET  ------------------------------------- #
"""
    Objetivo:
        Processa um arquivo CSV de entrada, dividindo-o em múltiplos arquivos CSV por prefixo.
        Gera:
          1. Um arquivo sem registros que começam com "STANZA"
          2. Arquivos separados para cada prefixo encontrado antes do primeiro '_'
    Args:
        input_file (str): Caminho completo para o arquivo CSV de entrada.
        output_dir (str): Diretório onde os arquivos processados serão salvos.
    Returns:
        None: A função não retorna valores, mas gera arquivos no diretório de saída.
"""
def process_csv_by_prefix(path_log: str, input_file: str, output_dir: str) -> None:
    #   Carrega o dataset completo do arquivo CSV
    df  =   pd.read_csv(input_file)

    #   Garante que o diretório de saída exista (cria se necessário)
    os.makedirs(output_dir, exist_ok=True)

    #   1. Criar novo CSV sem "STANZA"
    #   Filtra registros que NÃO começam com "STANZA"
    df_no_stanza            =   df[~df["item"].str.startswith("STANZA", na=False)]
    #   Define caminho para o arquivo sem STANZA
    output_no_stanza_path   =   os.path.join(output_dir, "dataset_merpy.csv")
    #   Salva o CSV filtrado
    df_no_stanza.to_csv(output_no_stanza_path, index=False)

    #   2. Obter todos os prefixos únicos (antes do primeiro "_")
    #   Filtra registros que contêm pelo menos um '_' para extração de prefixos
    df_filtered             =   df[df["item"].str.contains("_", na=False)]
    #   Extrai o prefixo (parte antes do primeiro '_')
    df_filtered["prefix"]   =   df_filtered["item"].str.split("_").str[0]
    #   Obtém lista única de prefixos
    prefixes                =   df_filtered["prefix"].unique().tolist()

    message =   f"Prefixos encontrados: {prefixes}"
    log_and_print(path_log, message, "info")

    #   3. Criar um ficheiro CSV por prefixo
    for prefix in prefixes:
        #   Filtra registros que começam com o prefixo atual seguido de '_'
        df_prefix   =   df[df["item"].str.startswith(f"{prefix}_", na=False)]
        #   Define caminho do arquivo de saída (nome em minúsculas)
        output_path =   os.path.join(output_dir, f"dataset_ontology_{prefix.lower()}.csv")
        #   Salva o CSV do prefixo atual
        df_prefix.to_csv(output_path, index=False)