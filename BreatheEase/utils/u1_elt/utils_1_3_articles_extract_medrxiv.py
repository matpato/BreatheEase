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
from datetime import datetime, timedelta    #   Classes para manipulação avançada de datas/horas e cálculo de diferenças temporais

#   Comunicação de rede e internet
import requests #   Permite enviar pedidos HTTP de forma simples e intuitiva
from bs4 import BeautifulSoup   #   Biblioteca para análise de HTML/XML e web scraping

#   Tipagem estática e padrões avançados
from typing import Any, Dict, List, Tuple    #   Tipos para anotações estáticas e documentação

#   Processamento de texto e linguagem
from langdetect import detect, DetectorFactory   #   Deteta idiomas em textos; DetectorFactory permite configuração do detetor

#   Visualização e interface
from tqdm import tqdm   #   Fornece barras de progresso rápidas e personalizáveis para loops

# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print

# --------------------------------------  SAVE   -------------------------------------- #
from utils.u1_elt.utils_1_0_articles_save import save_json_file, save_csv_file


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# -------------------------------------  MEDRXIV  ------------------------------------- #
"""
    Objetivo:
        Extrai artigos da API do MedRxiv com base em configurações fornecidas.
    Args:
        config (Any): Objeto de configuração com parâmetros para a extração.
"""
def extract_medrxiv(config: Any) -> int: #None:
    #   Preparar pesquisa na MedRxiv
    keywords, split_dates   =   prepare_medrxiv(config)

    #   Pesquisar artigos na MedRxiv
    #search_medrxiv(keywords, split_dates, config)
    
    articles_saved = search_medrxiv(keywords, split_dates, config)

    #log_and_print(config.path_log, "Processo concluído!", "success")

    message = f"Processo concluído! {articles_saved} artigos extraídos do MedRxiv."
    log_and_print(config.path_log, message, "success")
    
    return articles_saved  # Retorna o número de artigos

"""
    Objetivo:
        Executa a pesquisa de artigos no MedRxiv utilizando os parâmetros preparados.
        Processa e salva os resultados encontrados.
    Args:
        keywords (List[str]): Lista de palavras-chave para filtragem.
        split_dates (List[Tuple[str, str]]): Intervalos de datas para pesquisa.
        config (Any): Objeto de configuração com parâmetros adicionais.
"""
def search_medrxiv(keywords: List[str], split_dates: List[Tuple[str, str]], config: Any) -> int: #None:
    #   Execuçãotar pesquisa
    log_and_print(config.path_log, "Pesquisando artigos no medRxiv...", "step")

    articles_total      =   0   #   Total de artigos encontrados 
    total_filtered      =   0   #   Artigos que contém pelo menos 1 palavra-chave

    #   Procurando por artigos em cada subintervalo de datas
    for start_date, end_date in split_dates:
        #   Artigos encontrados
        articles_found  =   search_medrxiv_articles(config.path_log,
                                                    start_date, 
                                                    end_date)

        #   Verificar quais artigos têm palavras-chave
        if articles_found:
            articles_filtered   =   filter_articles(config.path_log,
                                                    articles_found, 
                                                    keywords)
            
            if articles_filtered:
                print(f"Salvando {len(articles_filtered)} artigos filtrados de {start_date} a {end_date}...")
                for article in tqdm(articles_filtered):
                    #   Guardar artigo
                    save_medrxiv_article(config, article)

                articles_total      +=  len(articles_found)
                total_filtered   +=  len(articles_filtered)

    print(f"\nTotal de artigos coletados: {articles_total}")
    print(f"Total de artigos que passaram no filtro: {total_filtered}")
    print(f"Artigos salvos em JSON: {config.dir_01_elt_articles_json}")

    return total_filtered  # Retorna o número de artigos salvos

"""
    Objetivo:
        Procura artigos na API do MedRxiv em um intervalo de datas específico.
    Args:
        log (str): Caminho para o arquivo de log.
        start_date (str): Data inicial do intervalo (formato "YYYY-MM-DD").
        end_date (str): Data final do intervalo (formato "YYYY-MM-DD").
    Returns:
        List[Dict[str, Any]]: Lista de artigos encontrados no formato dicionário.
"""
def search_medrxiv_articles(log: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
    #   Criar URL de pesquisa
    url         =   f"https://api.biorxiv.org/details/medrxiv/{start_date}/{end_date}"

    #   Verificar resposta do url
    response    =   requests.get(url)
    if response.status_code != 200:
        message_error = f"Erro ao pesquisar artigos ({start_date} - {end_date}): {response.status_code}"
        log_and_print(log, message_error, "error")
        return []
    
    #   Obtendo artigos
    articles    =   response.json().get("collection", [])
    message_info    =   f"Total de artigos retornados ({start_date} - {end_date}): {len(articles)}"
    log_and_print(log, message_info, "info")

    return articles

# -------------------------------------  FORMATAR  ------------------------------------ #
"""
    Objetivo:
        Prepara os parâmetros necessários para a pesquisa no MedRxiv.
        Configura palavras-chave e divide o intervalo de datas em subperíodos.
    Args:
        config (Any): Objeto de configuração com parâmetros para a extração.
    Returns:
        Tuple[List[str], List[Tuple[str, str]]]: 
            Lista de palavras-chave e lista de tuplas com intervalos de datas.
"""
def prepare_medrxiv(config: Any) -> Tuple[List[str], List[Tuple[str, str]]]:
    log_and_print(config.path_log, "Preparando pesquisa na MedRxiv", "step")

    #   Garante que a detecção de idioma seja sempre a mesma para o mesmo texto
    DetectorFactory.seed    =   0

    keywords    =   config.keywords
    #   Garantir que as palavras-chave estão em letras minusculas
    for i in range(len(keywords)):
        keywords[i] = keywords[i].lower()

    #   Dividir a busca em períodos
    split_dates     =   split_publication_dates(config.start_date, 
                                                config.end_date, 
                                                config.medrxiv_days)

    return keywords, split_dates

"""
    Objetivo:
        Divide um intervalo de datas em subintervalos menores para consultas paginadas.
    Args:
        start_date (str): Data inicial no formato "YYYY-MM-DD".
        end_date (str): Data final no formato "YYYY-MM-DD".
        medrxiv_days (int): Número de dias por subintervalo.
    Returns:
        List[Tuple[str, str]]: Lista de tuplas com datas de início e fim dos subintervalos.
"""
def split_publication_dates(start_date: str, end_date: str, medrxiv_days: int) -> List[Tuple[str, str]]:
    start_date  =   datetime.strptime(start_date.replace("/", "-"), "%Y-%m-%d")
    end_date    =   datetime.strptime(end_date.replace("/", "-"), "%Y-%m-%d")

    split_dates =   []

    while start_date < end_date:
        data_prox   =   start_date + timedelta(days=medrxiv_days)
        split_dates.append((start_date.strftime("%Y-%m-%d"), min(data_prox, end_date).strftime("%Y-%m-%d")))
        start_date  =   data_prox

    return split_dates

"""
    Objetivo:
        Filtra artigos com base na presença de palavras-chave no título ou resumo.
    Args:
        log (str): Caminho para o arquivo de log.
        articles (List[Dict[str, Any]]): Lista de artigos para filtrar.
        keywords (List[str]): Palavras-chave usadas como critério de filtro.
    Returns:
        List[Dict[str, Any]]: Artigos que atendem aos critérios de filtragem.
"""
def filter_articles(log: str, articles: List[Dict[str, Any]], keywords: List[str]) -> List[Dict[str, Any]]:
    articles_filtered   =   []                                  #   Artigos filtrados

    #   Verificar cada artigo
    for article in articles:
        title           =   article.get("title", "").lower()    #   Obter Titulo
        abstract        =   article.get("abstract", "").lower() #   Obter Resumo

        #   Verificar se Titulo ou Resumo tem palavras-chave
        if any(word in title or word in abstract for word in keywords):
            articles_filtered.append(article)                   #   Adicionar artigo a lista de artigos aptos

    message =   f"Total de artigos após filtragem por palavras-chave: {len(articles_filtered)}"
    log_and_print(log, message, "info")

    return articles_filtered

"""
    Objetivo:
        Remove quebras de linha e espaços excessivos de textos.
    Args:
        text (str): Texto original a ser processado.
    Returns:
        str: Texto limpo sem quebras de linha e com espaçamento normalizado.
"""
def clean_text(text: str) -> str:
    return text.replace("\n", " ").strip() if text else "Desconhecido"

# --------------------------------------  SAVE   -------------------------------------- #
"""
    Objetivo:
        Guarda um artigo no formato JSON e registra seus metadados em CSV.
    Args:
        config (Any): Objeto de configuração com caminhos de saída.
        article (Dict[str, Any]): Dados do artigo a ser salvo.
    Returns:
        List[List[str]]: Metadados formatados para registro em CSV.
"""
def save_medrxiv_article(config: Any, article: Dict[str, Any]) -> List[List[str]]:
    #   Obter detalhes do artigo (guarda json)
    details    =   fetch_article_details_medrxiv(config, article)

    #   Guardar detalhes dos artigos no ficheiro CSV
    save_csv_file(config.path_01_elt_articles_csv_file, details)

"""
    Objetivo:
        Recolhe detalhes completos de um artigo para armazenamento estruturado.
    Args:
        config (Any): Objeto de configuração com parâmetros.
        article (Dict[str, Any]): Dados brutos do artigo da API.
    Returns:
        List[List[str]]: Metadados formatados para registro em CSV.
"""
def fetch_article_details_medrxiv(config: Any, article: Dict[str, Any]) -> List[List[str]]:
    articles_details    =   []

    #   Recolhendo Detalhes simples    
    paper_id            =   article.get("doi", "").replace("/", "_") or article.get("rel_doi", "sem_id")    #   Id do artigo
    title               =   article.get("title", "")                                                        #   Titulo
    abstract_text       =   article.get("abstract", "")                                                     #   Resumo
    journal             =   article.get("journal", "Desconhecido")                                          #   Publicação
    publication_date    =   article.get("date", "")                                                         #   Data de publicação

    #   Recolhendo autores
    authors             =   article.get("authors", "").split(", ")
    authors_data        =   []
    authors_list_csv    =   []
    for author in authors:
        name_parts      =   author.split(" ")
        first_name      =   name_parts[0] if name_parts else ""
        last_name       =   name_parts[-1] if len(name_parts) > 1 else ""
        middle_names    =   name_parts[1:-1] if len(name_parts) > 2 else []
        email, affiliation =    extract_author_details(article.get("doi", ""), config.medrxiv_modo)

        #   Juntando informações dos autores
        authors_data.append({
            "first": first_name,
            "middle": middle_names,
            "last": last_name,
            "suffix": "",
            "email": email,
            "affiliation": affiliation
        })

        #   Preparando autores para o formato do CSV
        authors_list_csv.append(f"{first_name} {first_name} ({email})")

    #   Detectar o idioma do artigo
    language            =   language_detect(title, abstract_text)                                           #   Idioma

    #   Limpar textos do titulo e resumo de paragrafos
    title               =   clean_text(title)
    abstract_text       =   clean_text(abstract_text)

    #   Criar formato do ficheiro JSON
    article_data = {
        "paper_id": paper_id,
        "source": "medRxiv",
        "metadata": {
            "title": title,
            "authors": authors_data,
            "journal": journal,
            "publication_date": publication_date,
            "language": language
        },
        "abstract": [
            {
                "text": abstract_text,
                "cite_spans": [],
                "ref_spans": [],
                "section": "Abstract"
            }
        ],
        "body_text": [
            {
                "text": "Texto completo não recolhido.",
                "cite_spans": [],
                "ref_spans": [],
                "section": "Main Text"
            }
        ],
        "ref_entries": [],
        "back_matter": []
    }

    #   Guardar artigo no formato JSON
    save_json_file(config.dir_01_elt_articles_json, paper_id, article_data)

    #   Adicionar conteudo do artigo à lista de artigos
    articles_details.append([paper_id, "MedRxiv", title, "; ".join(authors_list_csv), abstract_text, journal, publication_date, language])

    return articles_details

"""
    Objetivo:
        Detecta o idioma principal de um artigo com base no título e resumo.
    Args:
        title (str): Título do artigo.
        abstract (str): Texto do resumo.
    Returns:
        str: Código do idioma detectado ou "Desconhecido" em caso de falha.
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

"""
    Objetivo:
        Extrai detalhes de autores (e-mail e afiliação) a partir da página do artigo.
    Args:
        doi (str): Identificador DOI do artigo.
        medrxiv_modo (bool): Flag para ativar/desativar coleta avançada.
    Returns:
        Tuple[str, str]: Tupla contendo e-mail e afiliação do autor.
"""
def extract_author_details(doi: str, medrxiv_modo: bool) -> Tuple[str, str]:
    email           =   "Não disponível"
    affiliation     =   "Não disponível"

    if medrxiv_modo:
        #   URL do artigo
        url_artigo  =   f"https://www.medrxiv.org/content/{doi}.full"
    
        #   Pesquisar URL do artigo
        response    =   requests.get(url_artigo)
        if response.status_code != 200:
            return email, affiliation

        soup        =   BeautifulSoup(response.text, "html.parser")

        #   Extrair email (procurando em tags típicas)
        email_tag   =   soup.find("a", href=lambda href: href and "mailto:" in href)
        if email_tag:
            email   =   email_tag.text.strip()

        # Extrair afiliação (procurando seções específicas)
        """
        affiliations    =   soup.find_all("div", class_="aff")
        if affiliations:
            affiliation =   "; ".join([af.text.strip() for af in aaffiliations])
        """
    return email, affiliation