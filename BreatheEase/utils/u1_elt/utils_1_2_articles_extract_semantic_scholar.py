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
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Matemática e operações numéricas
import math #   Disponibiliza funções matemáticas avançadas (trigonometria, logaritmos, constantes)

#   Comunicação de rede e internet
import requests #   Permite enviar pedidos HTTP de forma simples e intuitiva

#   Tipagem estática e padrões avançados
from typing import Any, Optional, Dict, List, Union    #   Tipos para anotações estáticas e documentação

#   Processamento de texto e linguagem
from langdetect import detect   #   Deteta automaticamente o idioma de um texto fornecido

#   Visualização e interface
from tqdm import tqdm   #   Fornece barras de progresso rápidas e personalizáveis para loops

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print

# --------------------------------------  SAVE   -------------------------------------- #
from utils.u1_elt.utils_1_0_articles_save import save_json_file, save_csv_file


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# --------------------------------  SEMANTIC SCHOLAR  --------------------------------- #
"""
    Objetivo:
        Coordena o processo completo de extração de artigos da Semantic Scholar.
    Args:
        config: Objeto de configuração contendo parâmetros para a extração (diretorias, limites, datas, etc.)
"""
def extract_semantic_scholar(config: Any) -> int: #None:
    #   Preparar pesquisa na Semantic Scholar
    log_and_print(config.path_log, "Preparando pesquisa na Semantic Scholar", "step")

    article_limit = config.article_limit_semantic_scholar
    #   Ajustar limite de artigos
    if config.semantic_scholar_modo:
        article_limit   =   adjust_limit(article_limit, config.keywords)
    
    output_json_dir =   config.dir_01_elt_articles_json

    #   Recolher artigos e seu conteudo da Semantic Scholar
    log_and_print(config.path_log, "Pesquisar artigos na PubMed", "step")
    articles    =   search_semantic_scholar(config.path_log, 
                                            config.keywords, 
                                            article_limit, 
                                            config.start_date, 
                                            config.end_date, 
                                            output_json_dir)

    #   Guardar detalhes dos artigos no ficheiro CSV
    log_and_print(config.path_log, "Guardar detalhes dos artigos", "step")
    save_csv_file(config.path_01_elt_articles_csv_file, articles)

    #message =   f"Processo concluído! Artigos salvos em: {output_json_dir}"
    #log_and_print(config.path_log, message, "success")

    message = f"Processo concluído! {len(articles)} artigos salvos em: {output_json_dir}"
    log_and_print(config.path_log, message, "success")
    return len(articles)  # Retorna o número de artigos



"""
    Objetivo:
        Extrair artigos e seus detalhes e guardá-los.
    Args:
        log: Referência para registro de logs
        keywords: Lista de palavras-chave para pesquisa
        article_limit: Limite de artigos por palavra-chave
        start_date: Data de início do período (formato: YYYY/MM/DD)
        end_date: Data de término do período (formato: YYYY/MM/DD)
        json_dir: Diretoria para salvar os arquivos JSON
    Returns:
        List[List[Union[str, int]]]: Lista de artigos processados com seus metadados
"""
def search_semantic_scholar(log: str, keywords: List[str], article_limit: int, start_date: str, end_date: str, json_dir: str) -> List[List[Union[str, int]]]:
    all_articles = []
    for keyword in keywords:
        message     =   f"Pesquisando artigos para: {keyword}"
        log_and_print(log, message, "info")
        
        papers      =   search_semantic_scholar_articles(log, keyword, article_limit)

        #   Obtendo detalhes dos artigos
        articles    =   fetch_article_details_semantic_scholar(log, papers, start_date, end_date, json_dir)
        all_articles.extend(articles)

        #   Pequena pausa para evitar bloqueios
        time.sleep(1)
    return all_articles

"""
    Objetivo:
        Executa uma pesquisa na API da Semantic Scholar para uma palavra-chave específica.
    Args:
        log: Referência para registro de logs
        query: Palavra-chave para pesquisa
        limit: Número máximo de resultados a retornar (padrão=100)        
    Returns:
        List[Dict[str, Any]]: Lista de artigos brutos retornados pela API
"""
def search_semantic_scholar_articles(log: str, query: str, limit: int = 100) -> List[Dict[str, Any]]:
    #   URL
    url     =   "https://api.semanticscholar.org/graph/v1/paper/search"
    #   Preparando parametros de pesquisa
    params  =   {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,abstract,url"
    }
    headers =   {"User-Agent": "Mozilla/5.0"}

    try:
        #   Realizando pesquisa
        response    =   requests.get(url, params=params, headers=headers)
        if response.status_code == 200:
            return response.json().get("data", [])
        else:
            message_error   =   f"Problema na pesquisa: {response.status_code} - {response.text}"
            log_and_print(log, message_error, "error")
            return []
    except Exception as e:
        message_exception   =   f"Erro ao conectar com a API: {e}"
        log_and_print(log, message_exception, "error")
        return []

"""
    Objetivo:
        Processa artigos brutos da Semantic Scholar, extrai metadados relevantes,
        filtra por intervalo de datas, detecta idioma e salva em formato JSON.
    Args:
        log: Referência para registro de logs
        papers: Lista de artigos brutos da API
        start_date: Data de início do período (formato: YYYY/MM/DD)
        end_date: Data de término do período (formato: YYYY/MM/DD)
        json_dir: Diretoria para salvar os arquivos JSON        
    Returns:
        List[List[Union[str, int]]]: Lista de artigos processados com metadados
"""
def fetch_article_details_semantic_scholar(log: str, papers: List[Dict[str, Any]], start_date: str, end_date: str, json_dir: str) -> List[List[Union[str, int]]]:
    articles = []
    for paper in tqdm(papers, desc="Processando artigos"):
        paper_id    =   paper.get("paperId", "Desconhecido")                        #   ID do Artigo

        #   Verificar e formatar a data
        year        =   paper.get("year")                                           #   Data de Publicação
        formatted_date = format_date(year)
        if formatted_date and (formatted_date < start_date or formatted_date > end_date):
            message =   f"Artigo {paper_id} fora do intervalo de datas ({year}), ignorando..."
            log_and_print(log, message, "info")
            continue

        #   Recolher Conteudo        
        title       =   clean_text(paper.get("title", "Sem título"))                #   Titulo
        authors_raw =   paper.get("authors", [])                                    #   Autores
        abstract    =   clean_text(paper.get("abstract", "Sem resumo disponível"))  #   Resumo
        url         =   paper.get("url", "#")                                       #   URL

        #   Detectar o idioma do artigo
        language    =   language_detect(title, abstract)                            #   Idioma
        
        #   Estruturar autores
        authors = [
            {
                "first": a["name"].split()[0] if " " in a["name"] else a["name"],
                "middle": a["name"].split()[1:-1] if len(a["name"].split()) > 2 else [],
                "last": a["name"].split()[-1] if " " in a["name"] else a["name"],
                "suffix": "",
                "email": "",
                "affiliation": {}
            }
            for a in authors_raw
        ]

        # Criar JSON no formato correto
        article_data = {
            "paper_id": paper_id,
            "source": "Semantic Scholar",
            "metadata": {
                "title": title,
                "authors": authors,
                "journal": "Desconhecido",  # Semantic Scholar não retorna diretamente
                "publication_date": formatted_date if formatted_date else "Desconhecida",
                "language": language
            },
            "abstract": [
                {
                    "text": abstract,
                    "cite_spans": [],
                    "ref_spans": [],
                    "section": "Abstract"
                }
            ],
            "body_text": [
                {
                    "text": "Texto completo não disponível.",
                    "cite_spans": [],
                    "ref_spans": [],
                    "section": "Main Text"
                }
            ],
            "ref_entries": {},
            "back_matter": []
        }

        #   Guardar artigo no formato JSON
        save_json_file(json_dir, paper_id, article_data)

        articles.append([paper_id, "Semantic Scholar", title, ", ".join([a["name"] for a in authors_raw]), abstract, "Desconhecido", formatted_date if formatted_date else "Desconhecida", "Desconhecido"])

    return articles

"""
    Objetivo:
        Detecta o idioma principal do artigo.
    Args:
        title: Título do artigo
        abstract: Resumo do artigo  
    Returns:
        str: Código do idioma detectado ou 'Desconhecido' em caso de falha
"""
def language_detect(title: str, abstract: str) -> str:
    #   Usar title se disponivel; se não usa o resumo 
    text    =   title if title else abstract
    if not text.strip():
        return "Desconhecido"
    
    #   Verificar idioma
    try:
        return detect(text)
    except:
        return "Desconhecido"
    
# -------------------------------------  FORMATAR  ------------------------------------ #
"""
    Objetivo:
        Ajusta o limite de artigos por palavra-chave com base no número total de palavras-chave.
        Garante um mínimo de 1 artigo por palavra-chave.
    Args:
        article_limit: Limite total de artigos desejado
        keywords: Lista de palavras-chave para pesquisa
    Returns:
        int: Limite ajustado por palavra-chave
"""
def adjust_limit(article_limit: int, keywords: List[str]) -> int:
    #   Número de palavras-chave
    num_keywords    =   len(keywords)
    #   Divide o nº limite pelo nº de palavras-chave
    article_limit   =   math.ceil(article_limit / num_keywords)
    if article_limit == 0:
        article_limit = 1   #   Se o limite tiver ficado em zero é mudado para 1
    return article_limit

"""
    Objetivo:
        Converte um ano em formato de data completo (YYYY/MM/DD).
    Args:
        year: Ano de publicação (valor inteiro)
    Returns:
        Optional[str]: Data formatada (YYYY/MM/DD) ou None se inválido
"""
def format_date(year: Optional[int]) -> Optional[str]:
    try:
        return datetime.strptime(str(year), "%Y").strftime("%Y/%m/%d")
    except ValueError:
        return None

"""
    Objetivo:
        Remove quebras de linha e espaços desnecessários de textos.
    Args:
        text: Texto original a ser processado
    Returns:
        str: Texto limpo ou 'Desconhecido' se vazio
"""
def clean_text(text: Optional[str]) -> str:
    return text.replace("\n", " ").strip() if text else "Desconhecido"