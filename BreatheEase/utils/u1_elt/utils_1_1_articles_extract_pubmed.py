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
import sys  #   Fornece acesso a variáveis e funções do interpretador Python

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Acesso a dados biomédicos e NCBI
from Bio import Entrez, Medline #   Fornece acesso às bases de dados da NCBI (Entrez) e parser para registos Medline

#   Tipagem estática e padrões avançados
from typing import Any, Optional, List  #   Tipos para anotações estáticas e documentação

#   Visualização e interface
from tqdm import tqdm   #   Fornece barras de progresso rápidas e personalizáveis para loops

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_2_config import verify_section_config

# --------------------------------------  SAVE   -------------------------------------- #
from utils.u1_elt.utils_1_0_articles_save import save_json_file, save_csv_file


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# -------------------------------------  PUBMED   ------------------------------------- #
"""
    Objetivo:
        Coordena todo o processo de extração de artigos da PubMed, incluindo:
            - Configuração inicial
            - Pesquisa de IDs de artigos
            - Obtenção de detalhes dos artigos
            - Armazenamento dos resultados em JSON e CSV
        Args:
            config: Objeto de configuração contendo todos os parâmetros necessários
    """
def extract_pubmed(config: Any) -> int: #None:
    #   Preparar pesquisa na PubMed
    log_and_print(config.path_log, "Preparando pesquisa na PubMed", "step")

    #   Verificar email
    Entrez.email    =   config.email
    if not Entrez.email:
        log_and_print(config.path_log, "O campo 'email' está vazio no config.ini", "error")
        
        sys.exit()

    #   Pesquisar artigos na PubMed
    log_and_print(config.path_log, "Pesquisar artigos na PubMed", "step")
    pubmed_ids  =   search_pubmed(config.path_log, 
                                  config.keywords, 
                                  config.article_limit_pubmed, 
                                  config.start_date, 
                                  config.end_date)

    if not pubmed_ids:
        log_and_print(config.path_log, "Nenhum artigo encontrado.", "info")
        sys.exit()
    
    #   Obter detalhes dos artigos PubMed
    articles = fetch_article_details_pubmed(config.path_log, pubmed_ids, config.start_date, config.end_date, config.dir_01_elt_articles_json)

    #   Guardar detalhes dos artigos no ficheiro CSV
    log_and_print(config.path_log, "Guardar detalhes dos artigos", "step")
    save_csv_file(config.path_01_elt_articles_csv_file, articles)

    #message = f"Processo concluído! Artigos guardados em: {config.dir_01_elt_articles_json}"
    #log_and_print(config.path_log, message, "success")

    message = f"Processo concluído! {len(articles)} artigos guardados em: {config.dir_01_elt_articles_json}"
    log_and_print(config.path_log, message, "success")
    return len(articles)  # Retorna o número de artigo

"""
    Objetivo:
        ealiza uma pesquisa na base de dados da PubMed com base nos critérios fornecidos
    Args:
        path_log: Caminho para o arquivo de log
        keywords: Lista de palavras-chave para pesquisa
        max_results: Número máximo de resultados a retornar (padrão=100)
        start_date: Data de início do período (formato YYYY/MM/DD)
        end_date: Data final do período (formato YYYY/MM/DD)
    Returns:
        Lista de IDs dos artigos encontrados na PubMed
"""
def search_pubmed(path_log: str, keywords: List[str], max_results: int = 100, start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[str]:
    #   Criar query de pesquisa
    query   =   " OR ".join([f'"{kw}"[Title/Abstract]' for kw in keywords])

    #   Adicionar intervalo de datas à query
    if start_date and end_date:
        query   +=  f' AND ("{start_date}"[Date - Publication] : "{end_date}"[Date - Publication])'
    
    #   Procurar artigos na PubMed
    message = f"Procurando artigos na PubMed com a query: {query}"
    log_and_print(path_log, message, "normal")
    try:
        handle  =   Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
        record  =   Entrez.read(handle)
        handle.close()
        return record["IdList"]
    except Exception as e:
        message_error = f"Erro na procura: {e}"
        log_and_print(path_log, message_error, "error")
        sys.exit()

"""
    Objetivo:
        Obtém os detalhes completos dos artigos a partir de seus IDs PubMed, processa as informações e armazena em formato JSON
    Args:
        log: Caminho para o arquivo de log
        pubmed_ids: Lista de IDs PubMed para processar
        start_date: Data de início do filtro (formato YYYY/MM/DD)
        end_date: Data final do filtro (formato YYYY/MM/DD)
        json_dir: Diretoria para armazenar os arquivos JSON
    Returns:
        Lista de artigos com informações resumidas para exportação CSV
"""
def fetch_article_details_pubmed(log: str, pubmed_ids: List[str], start_date: str, end_date: str, json_dir: str) -> List[List[str]]:
    articles    =   []

    for pmid in tqdm(pubmed_ids, desc="Obtendo detalhes dos artigos"):

        try:
            handle  =   Entrez.efetch(db="pubmed", id=pmid, rettype="medline", retmode="text")
            record  =   Medline.read(handle)
            handle.close()

            #   Verificar data de publicação do artigo
            publication_date    =   record.get("DP", "Data desconhecida")           #   Data de publicação
            formatted_date      =   parse_pubmed_date(publication_date)
            if formatted_date and (formatted_date < start_date or formatted_date > end_date):
                message =   f"Artigo {pmid} fora do intervalo de datas ({publication_date}), ignorando..."
                log_and_print(log, message, "normal")
                continue

            #   Recolher Conteudo
            title               =   record.get("TI", "Sem título")                  #   Titulo
            authors_raw         =   record.get("AU", ["Desconhecido"])              #   Autores
            affiliations_raw    =   record.get("AD", [])                            #   Afiliações podem conter e-mails
            abstract_text       =   record.get("AB", "Sem resumo disponível")       #   Resumo
            journal             =   record.get("JT", "Jornal Desconhecido")         #   Publicação
            language            =   record.get("LA", ["Desconhecido"])[0]           #   Idioma
            ref_entries         =   {"PMID_REFERENCES": record.get("RF", [])}
            back_matter         =   record.get("OT", [])

            #   Consolidando autores, emails e afiliações
            authors             =   []
            affiliations        =   []
            emails              =   []
            
            for aff in affiliations_raw:
                extracted_emails = []
                words = aff.split()
                for word in words:
                    if "@" in word:
                        email = word.strip(',.;')  # Remover pontuações indesejadas
                        extracted_emails.append(email)
                
                # Remover e-mails da afiliação
                for email in extracted_emails:
                    aff = aff.replace(email, "").strip()
                
                # Remover palavras desnecessárias
                aff = aff.replace("Electronic address:", "").replace("EMAIL:", "").replace("email:", "").strip()

                if extracted_emails:
                    emails.append(", ".join(extracted_emails))
                else:
                    emails.append("Não disponível")

                affiliations.append(aff if aff else "Não disponível")

            for i, author in enumerate(authors_raw):
                name_parts      =   author.split()
                first_name      =   name_parts[0] if len(name_parts) > 0 else ""
                last_name       =   name_parts[-1] if len(name_parts) > 1 else first_name
                middle_names    =   name_parts[1:-1] if len(name_parts) > 2 else []
                
                email           =   emails[i] if i < len(emails) else "Não disponível"
                affiliation     =   affiliations[i] if i < len(affiliations) else "Não disponível"

                #   Juntando informações dos autores
                authors.append({
                    "first": first_name,
                    "middle": middle_names,
                    "last": last_name,
                    "suffix": "",
                    "email": email,
                    "affiliation": affiliation
                })
            
            #   Criar formato do ficheiro JSON
            article_data = {
                "paper_id": pmid,
                "source": "PubMed",
                "metadata": {
                    "title": title,
                    "authors": authors,
                    "journal": journal,
                    "publication_date": formatted_date if formatted_date else publication_date,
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
                "ref_entries": ref_entries,
                "back_matter": back_matter
            }
            
            #   Guardar artigo no formato JSON
            save_json_file(json_dir, pmid, article_data)

            #   Criar lista de autores
            authors_list = [f"{a['first']} {a['last']} ({a['email']})" for a in authors]

            #   Adicionar conteudo do artigo à lista de artigos
            articles.append([pmid, "PubMed", title, ", ".join(authors_list), abstract_text, journal, formatted_date if formatted_date else publication_date, language])
        
        except Exception as e:
            message_error   =   f"Erro ao obter detalhes do artigo {pmid}: {e}"
            log_and_print(log, message_error, "error")
        
        time.sleep(0.3)
    
    return articles

# -------------------------------------  FORMATAR  ------------------------------------ #
"""
    Objetivo:
        Converte a data do formato PubMed para um formato padronizado (YYYY/MM/DD)
    Args:
        pub_date: String contendo a data no formato original da PubMed
    Returns:
        String com data formatada ou None se não for possível converter
"""
def parse_pubmed_date(pub_date: str) -> Optional[str]:
    pub_date    =   pub_date.replace("May-Jun", "May").strip()
    
    for fmt in ["%Y %b %d", "%Y %b", "%Y"]:
        try:
            return datetime.strptime(pub_date, fmt).strftime("%Y/%m/%d")
        except ValueError:
            continue
    return None