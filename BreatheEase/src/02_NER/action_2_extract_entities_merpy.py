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
import os                           #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
import shutil                       #   Oferece operações de alto nível em ficheiros (cópia, movimento, remoção)
import subprocess                   #   Permite executar comandos do sistema/subprocessos diretamente a partir do código Python
import traceback                    #   Facilita o rastreio e tratamento de exceções com detalhes completos do stack trace
from collections import defaultdict #   Fornece dicionários com valores padrão pré-definidos para chaves inexistentes

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Serialização e formatos de dados estruturados
import json #   Permite codificar e decodificar dados no formato JSON (JavaScript Object Notation)
import csv  #   Permite ler e escrever ficheiros no formato CSV (valores separados por vírgulas)

#   Acesso a dados biomédicos e NCBI
import merpy                        #   Biblioteca especializada para processamento de texto biomédico e reconhecimento de entidades

#   Visualização e interface
from tqdm import tqdm   #   Fornece barras de progresso rápidas e personalizáveis para loops

# ------------------------------------ IMPRESSÃO ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close, print_action, print_step

# ---------------------------------- CONFIGURAÇÕES ---------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

# --------------------------------------  MERPY  -------------------------------------- #
from utils.u2_ner.utils_2_0_merpy_ontologies import check_gawk_installed, merpy_download, merpy_inspect, merpy_copy_ontologies, merpy_test

# ----------------------------------  BLACKLIST  -------------------------------------- #
from utils.u2_ner.utils_2_1_blacklist import filter_text_with_blacklist   # <-- NOVO

# ************************************************************************************* #
# ***********************************   VARIABLES   *********************************** #
# ************************************************************************************* #
RESPIRATORY_TERMS   =   ["pneumonia","asthma","bronchitis","respiratory disease","covid-19","lung disease"]


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Prepara as diretorias necessárias para o processamento, criando-as se não existirem.
    Args:
        cfg (MyConfiguration): Instância de configuração do projeto contendo caminhos.
    Returns:
        tuple[str, str]: Tupla contendo:
            - Caminho da diretoria de léxicos
            - Caminho da diretoria de saída para JSONs de entidades
"""
def prepare_dir(cfg: MyConfiguration) -> tuple[str, str]:
    log_and_print(cfg.path_log, "Preparar diretorias", "step")
    #   Diretoria com os lexicons
    lexicon_dir     =   cfg.dir_lexicon
    #   Diretoria para guardar os JSON com as entidades
    output_json_dir =   cfg.dir_02_ner_entities_json_merpy 

    #   Criar diretoria se a mesma não existir
    os.makedirs(lexicon_dir, exist_ok=True)
    message_l = f"Diretoria {lexicon_dir} criada/verificada!"
    log_and_print(cfg.path_log, message_l, "normal")

    #   Criar diretoria se a mesma não existir
    os.makedirs(output_json_dir, exist_ok=True)
    message_o = f"Diretoria {output_json_dir} criada/verificada!"
    log_and_print(cfg.path_log, message_o, "normal")
    
    return lexicon_dir, output_json_dir

# --------------------------------------  MERPY  -------------------------------------- #
"""
    Objetivo:
        Configura o ambiente Merpy verificando dependências, baixando léxicos 
        e copiando ontologias para a diretoria especificada.
    Args:
        path_log (str): Caminho completo para o arquivo de log
        lexicon_dir (str): Diretoria de destino para as ontologias
"""
def prepare_merpy(path_log: str, lexicon_dir: str) -> None:
    log_and_print(path_log, "Preparar Merpy", "step")

    # print("[Debug]: Verificando gawk...")
    log_and_print(path_log, "Verificando gawk...", "normal")

    if check_gawk_installed(path_log):
        # print("[Debug]: Verificando gawk...")
        log_and_print(path_log, "Carregando lexicons MERPY...", "normal")

        try:
            #   ownload e configuração dos léxicos
            # merpy.download_lexicons()
            merpy_download(path_log)
            merpy.show_lexicons()
            lexicon_files   =   merpy_inspect(path_log)
            #   Copiar ontologias para diretoria do projeto
            merpy_copy_ontologies(path_log, lexicon_dir, lexicon_files)

        except Exception as e:
            # print(f"Erro ao baixar léxicos: {e}")
            message =   f"Erro ao baixar léxicos: {e}"
            log_and_print(path_log, message, "normal")

"""
    Objetivo:
        Processa artigos científicos para extração de entidades usando léxicos configurados.
        Salva resultados em JSON e gera estatísticas de entidades.
    Args:
        path_log (str): Caminho completo para o arquivo de log
        config (MyConfiguration): Instância de configuração do projeto
"""
def process_articles(path_log: str, config: MyConfiguration) -> None:
    #   Obter Configurações de diretorias
    input_dir   =   config.dir_01_elt_articles_json
    output_dir  =   config.dir_02_ner_entities_json_merpy
    #   Obter Configurações de ontologias
    lexicons    =   config.active_lexicons
    #   Obter diretoria das blacklists
    blacklist_dir = config.dir_02_ner_blacklist_entities   # <-- NOVO

    #   Listar arquivos JSON para processamento
    json_files  =   [f for f in os.listdir(input_dir) if f.endswith(".json")]

    if not json_files:
        # print("Nenhum arquivo encontrado")
        log_and_print(path_log, "Nenhum arquivo encontrado", "error")
        return
    
    #   Dicionário para armazenar estatísticas de entidades
    entity_stats    =   defaultdict(lambda: {
        "total_freq": 0,
        "num_articles": 0,
        "articles": [],
        "lexicons": set(),
        "uris": set()
    })

    #   dicionário para guardar entidades por artigo
    article_entities = defaultdict(lambda: defaultdict(lambda: {"freq": 0, "lexicons": set(), "uris": set()}))

    #   Processar cada artigo com barra de progresso
    for file in tqdm(json_files, desc="Processando artigos"):
        try:
            with open(os.path.join(input_dir, file), "r", encoding="utf-8") as f:
                data    =   json.load(f)

            paper_id    =   data.get("paper_id", file.replace(".json", ""))
            
            #   Estrutura para resultados do artigo
            result  =   {
                "id": paper_id,
                "source": data.get("source", "unknown"),
                "entities": {},
                "sections": {
                    "title": [],
                    "abstract": [],
                    "body_text": []
                }
            }

            #   Extrair texto das seções
            sections    =   {
                "title": data.get("metadata", {}).get("title", ""),
                "abstract": " ".join([a["text"] for a in data.get("abstract", []) if "text" in a]),
                "body_text": " ".join([b["text"] for b in data.get("body_text", []) if "text" in b])
            }

            #   Processar cada seção (título, resumo, texto principal)
            for section, text in sections.items():
                if text:
                    #   Extrair entidades usando Merpy, agora com blacklist
                    entities, details   =   extract_entities(path_log, text, lexicons, blacklist_dir)  # <-- passamos blacklist_dir

                    #   Se nenhuma entidade encontrada, usar fallback
                    if not entities:
                        entities, details   =   simple_text_search(text, RESPIRATORY_TERMS)
                    
                    #   Atualizar resultados e estatísticas
                    for ent, count in entities.items():
                        result["entities"][ent]             =   result["entities"].get(ent, 0) + count
                        entity_stats[ent]["total_freq"]     +=  count
                        entity_stats[ent]["num_articles"]   +=  1
                        entity_stats[ent]["articles"].append(paper_id)

                        # Atualizar article_entities
                        art_ent = article_entities[paper_id][ent]
                        art_ent["freq"] += count
                        # Adicionar léxicos e URIs a partir dos detalhes
                        for d in details:
                            if d["text"] == ent:
                                # Atualiza estatísticas consolidadas
                                entity_stats[ent]["lexicons"].add(d["lexicon"])
                                if d["uri"]:
                                    entity_stats[ent]["uris"].add(d["uri"])
                                # Atualiza dicionário por artigo
                                art_ent["lexicons"].add(d["lexicon"])
                                if d["uri"]:
                                    art_ent["uris"].add(d["uri"])
                        
                    result["sections"][section].extend(details)

            #   Salvar resultado do artigo
            with open(os.path.join(output_dir, file), "w", encoding="utf-8") as f:
                json.dump(result, f, indent=4, ensure_ascii=False)

        except Exception as e:
            # print(f"Erro ao processar {file}: {e}")
            message_error   =   f"Erro ao processar {file}: {e}"
            log_and_print(path_log, message_error, "error")
    
    # Salvar estatísticas consolidadas
    save_entity_stats(path_log, config.path_02_ner_entities_csv_file_merpy, entity_stats)
    # guardar o ficheiro de entidades por artigo
    article_csv_path = os.path.join(config.dir_02_ner_entities_merpy, "entities_articles.csv")
    save_article_entities_csv(path_log, article_csv_path, article_entities)

"""
    Objetivo:
        Método de fallback para busca simples de termos quando o Merpy não encontra entidades.
    Args:
        text (str): Texto onde será realizada a busca
        terms (list[str]): Lista de termos para busca
    Returns:
        tuple[dict, list]: 
            - Dicionário com termos encontrados e suas frequências
            - Lista de detalhes das ocorrências
"""
def simple_text_search(text: str, terms: list[str]) -> tuple[dict, list]:
    #   Estruturas para resultados
    found   =   defaultdict(int)
    details =   []
    
    text_lower  =   text.lower()
    for term in terms:
        term_lower  =   term.lower()
        start       =   0
        #   Procurar todas as ocorrências do termo no texto
        while True:
            idx =   text_lower.find(term_lower, start)
            if idx == -1:
                break
            found[term] +=  1
            details.append({
                "text": term,
                "start": idx,
                "end": idx + len(term),
                "uri": "",
                "lexicon": "fallback"
            })
            start   =   idx + len(term)
    
    return dict(found), details

def get_ontology_prefix(uri: str) -> str:
    """Extrai o prefixo da ontologia a partir de uma URI OBO."""
    if not uri:
        return "unknown"
    # Exemplo: http://purl.obolibrary.org/obo/HP_0025153 -> HP
    # http://purl.obolibrary.org/obo/UBERON_0000922 -> UBERON
    parts = uri.split('/')
    if 'obo' in parts[-2]:
        # Formato .../obo/HP_0025153
        identifier = parts[-1]
    else:
        # Outro formato, tenta o último segmento
        identifier = parts[-1]
    # Separa pelo underscore
    prefix = identifier.split('_')[0]
    return prefix.upper()

# -----------------------------------   ENTIDADES   ----------------------------------- #
"""
    Objetivo:
        Extrai entidades de um texto usando léxicos do Merpy, aplicando filtragem de blacklist.
    Args:
        path_log (str): Caminho para o arquivo de log
        text (str): Texto para extração de entidades
        lexicons (list[str]): Lista de léxicos a serem utilizados
        blacklist_dir (str): Diretoria onde estão as blacklists
    Returns:
        tuple[dict, list]:
            - Dicionário de entidades e suas frequências
            - Lista de detalhes das entidades encontradas
"""
def extract_entities(path_log: str, text: str, lexicons: list[str], blacklist_dir: str) -> tuple[dict, list]:
    entities    =   {}
    details     =   []

    #   Validar entrada
    if not text or not isinstance(text, str):
        return entities, details
    
    #   Processar cada léxico
    for lexicon in lexicons:
        try:
            #   Aplicar filtragem com blacklist específica do léxico
            filtered_text = filter_text_with_blacklist(text, lexicon, blacklist_dir)
            if not filtered_text:
                continue

            #   Obter entidades usando Merpy
            ents    =   merpy.get_entities(filtered_text, lexicon)
            if not ents:
                continue
            
            #   Processar cada entidade detectada
            for ent in ents:
                if len(ent) < 4:    #   Entrada inválida
                    continue
                    
                start       =   int(ent[0])
                end         =   int(ent[1])
                text_ent    =   ent[2].strip()
                uri         =   ent[3]
                
                #   Filtrar entidades muito curtas
                if len(text_ent) < 3:
                    continue
                    
                #   Normalizar formatação do texto
                text_ent    =   text_ent[0].upper() + text_ent[1:]
                
                # Registar detalhes da entidade
                details.append({
                    "text": text_ent,
                    "start": start,
                    "end": end,
                    "uri": uri,
                    # "lexicon": lexicon
                    "lexicon": get_ontology_prefix(uri)
                })
                
                #   Atualizar contagem
                entities[text_ent]  =   entities.get(text_ent, 0) + 1
                
        except Exception as e:
            # print(f"Erro com {lexicon}: {e}")
            message =   f"Erro com {lexicon}: {e}"
            log_and_print(path_log, message, "error")
            continue
    
    return entities, details

# --------------------------------------  SAVE   -------------------------------------- #
"""
    Objetivo:
        Salva estatísticas das entidades em arquivo CSV.
    Args:
        path_log (str): Caminho para o arquivo de log
        output_csv (str): Caminho do arquivo CSV de saída
        stats (defaultdict): Dicionário com estatísticas das entidades
"""
def save_entity_stats(path_log: str, output_csv: str, stats: defaultdict) -> None:
    try:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer  =   csv.writer(f)
            
            #   Escrever cabeçalho
            # writer.writerow(["Entity", "Num Articles", "Total Frequency", "Articles", "Lexicons"])
            writer.writerow(["Entity", "Num Articles", "Total Frequency", "Articles", "Lexicons", "URIs"])
            
            #   Escrever dados ordenados por frequência
            for entity, data in sorted(stats.items(), key=lambda x: x[1]["total_freq"], reverse=True):
                writer.writerow([
                    entity,
                    data["num_articles"],
                    data["total_freq"],
                    ", ".join(data["articles"]),
                    ", ".join(data["lexicons"]),
                    ", ".join(data["uris"])
                ])
        # print(f"Estatísticas salvas em: {output_csv}")
        message =   f"Estatísticas salvas em: {output_csv}"
        log_and_print(path_log, message, "info")

        #   Gerar CSVs por léxico
        save_per_lexicon_csvs(path_log, output_csv, stats)

    except Exception as e:
        # print(f"Erro ao salvar estatísticas: {e}")
        message =   f"Erro ao salvar estatísticas: {e}"
        log_and_print(path_log, message, "info")

"""
    Objetivo:
        Salva estatísticas separadas por léxico em arquivos CSV individuais.
    Args:
        path_log (str): Caminho para o arquivo de log
        base_csv_path (str): Caminho base para os arquivos de saída
        stats (defaultdict): Dicionário com estatísticas das entidades
"""
def save_per_lexicon_csvs(path_log: str, base_csv_path: str, stats: defaultdict) -> None:
    output_dir  =   os.path.dirname(base_csv_path)
    lexicon_data    =   {}

    #   Agrupar entidades por lexicon
    for entity, data in stats.items():
        for lexicon in data["lexicons"]:
            if lexicon not in lexicon_data:
                lexicon_data[lexicon] = []

            lexicon_data[lexicon].append([
                entity,
                data["num_articles"],
                data["total_freq"],
                ", ".join(data["articles"]),
                ", ".join(data["lexicons"]),
                ", ".join(data.get("uris", []))
            ])

    #   Escrever um ficheiro CSV por lexicon
    for lexicon, rows in lexicon_data.items():
        filename    =   f"entities_{lexicon.upper()}.csv"
        filepath    =   os.path.join(output_dir, filename)

        #   Verificar se o ficheiro já existe
        file_exists =   os.path.isfile(filepath)

        with open(filepath, "a", newline="", encoding="utf-8") as f:
            writer  =   csv.writer(f)

            #   Escrever cabeçalho se for novo arquivo
            if not file_exists:
                writer.writerow(["Entity", "Num Articles", "Total Frequency", "Articles", "Lexicons", "URIs"])

            #   Escrever dados
            for row in rows:
                writer.writerow(row)

        # print(f"Salvo: {filepath}")
        message =   f"Salvo: {filepath}"
        log_and_print(path_log, message, "info")

# -----------------------------------   NOVO CSV   ----------------------------------- #
"""
    Objetivo:
        Guarda um ficheiro CSV com a estrutura:
        Entity, Lexicon, Article, Frequency, URIs
    Args:
        path_log (str): Caminho para o arquivo de log
        output_csv (str): Caminho do arquivo CSV de saída
        article_entities (dict): Dicionário com entidades por artigo
"""
def save_article_entities_csv(path_log: str, output_csv: str, article_entities: dict) -> None:
    """
    Guarda um ficheiro CSV com a estrutura:
    Entity, Lexicon, Article, Frequency, URIs
    """
    try:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Entity", "Lexicon", "Article", "Frequency", "URIs"])
            for article_id, entities in article_entities.items():
                for entity_name, data in entities.items():
                    # data é um dict com 'freq', 'lexicons' (set), 'uris' (set)
                    lexicons_str = ", ".join(sorted(data["lexicons"]))
                    uris_str = ", ".join(sorted(data["uris"]))
                    writer.writerow([
                        entity_name,
                        lexicons_str,
                        article_id,
                        data["freq"],
                        uris_str
                    ])
        message = f"Ficheiro de entidades por artigo salvo em: {output_csv}"
        log_and_print(path_log, message, "success")
    except Exception as e:
        message = f"Erro ao salvar ficheiro de entidades por artigo: {e}"
        log_and_print(path_log, message, "error")


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main() -> None:
    start   =   datetime.now()

    #   Obter configurações
    config  =   MyConfiguration.get_instance(ProjectPhase.NER)

    #   Criar diretoria de logs
    os.makedirs(config.dir_info_ner, exist_ok=True)

    #   Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_ner_2_merpy, start)
    path_log    =   config.path_log

    log_and_print(path_log, "FASE 02 NER - Extração de Entidades", "title")
    
    log_and_print(path_log, "Preparando extração de entidades Merpy", "action")

    #   Preparar diretoria
    prepare_dir(config)

    #   Preparar merpy
    prepare_merpy(path_log, config.dir_lexicon)

    log_and_print(path_log, "Extrair entidades", "step")

    log_and_print(path_log, "Iniciando extração de entidades...", "normal")

    #   Processar artigos
    process_articles(path_log, config)

    # print("Extração concluída!")
    log_and_print(path_log, "Extração concluída!", "success")

    #   Guardar Metadados
    metadata    =   f'Run: python action_2_extract_entities_merpy.py \n \
        Date: {datetime.now()} \n  \
        Duration: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()