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
import traceback                    #   Facilita o rastreio e tratamento de exceções com detalhes completos do stack trace
import hashlib                      #   Fornece algoritmos seguros de hash (SHA1, SHA256, MD5) para criptografia e verificação de dados
from pathlib import Path            #   Fornece uma interface orientada a objetos para manipulação de caminhos de arquivos e diretorias

#   Manipulação de tempo e datas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Estruturas de dados avançadas
import pandas as pd #   Biblioteca poderosa para manipulação e análise de dados com estruturas DataFrame/Series

#   Tipagem estática e padrões avançados
from typing import List #   Tipos para anotações estáticas e documentação:
                        #   - Estruturas de dados tipadas

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

# -------------------------------------  DATASET  ------------------------------------- #
from utils.u3_dataset.utils_3_0_metadata import (
    get_blacklist, 
    set_blacklist, 
    save_metadata,
    save_to_csv,
    valid_names,
    extract_entity_id_from_uri,
    extract_year_from_date,
    process_csv_by_prefix
)


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Prepara a diretoria de saída para o dataset, convertendo caminhos e criando diretorias necessários.
    Args:
        cfg (MyConfiguration): Instância de configuração do projeto contendo caminhos.
"""
def prepare_dir(cfg: MyConfiguration) -> None:
    log_and_print(cfg.path_log, "Preparar diretorias", "step")
    
    #   Converter caminhos para absolutos e criar diretorias necessárias
    cfg.path_03_dataset_csv_file    =   str(Path(cfg.path_03_dataset_csv_file).absolute())
    Path(cfg.path_03_dataset_csv_file).parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------  LOAD  -------------------------------------- #
"""
    Objetivo:
        Carrega e valida o dataframe de artigos com tratamento de datas.
    Args:
        path_log (str): Caminho para o arquivo de log.
        file_path (str): Caminho para o arquivo CSV de artigos.
    Returns:
        pd.DataFrame: Dataframe de artigos carregado e validado.

"""
def load_articles(path_log: str, file_path: str) -> pd.DataFrame:
    # print(f"Carregando artigos de: {file_path}")
    message =   f"Carregando artigos de: {file_path}"
    log_and_print(path_log, message, "normal")
    
    #   Carregar sem conversão automática de datas
    df  =   pd.read_csv(
        file_path,
        dtype={
            'ID': str,
            'Autores (com e-mails)': str,
            'Data de Publicação': str   #    Manter como string inicialmente
        },
        on_bad_lines='warn'
    )
    
    #   Verificar colunas essenciais
    required_cols = ['ID', 'Autores (com e-mails)', 'Data de Publicação']
    for col in required_cols:
        if col not in df.columns:
            message_error   =   f"Coluna obrigatória não encontrada: {col}"
            log_and_print(path_log, message_error, "error")
            raise ValueError(message_error)
    
    #   Extrair anos manualmente para evitar problemas com formatos de data
    df['year'] = df['Data de Publicação'].apply(extract_year_from_date)
    
    message_info    =   f"- Total de artigos carregados: {len(df)}"
    log_and_print(path_log, message_info, "info")
    
    #   Mostrar estatísticas de anos (apenas para os que puderam ser extraídos)
    valid_years = df[df['year'].notna()]['year']
    if not valid_years.empty:
        message_date    =   f"- Período coberto: {valid_years.min()} a {valid_years.max()}"
        log_and_print(path_log, message_date, "normal")
    else:
        log_and_print(path_log, "- AVISO: Não foi possível determinar o período coberto - verifique os formatos de data", "error")
    
    return df

"""
    Objetivo:
        Carrega e valida o dataframe de entidades MERPY.
    Args:
        path_log (str): Caminho para o arquivo de log.
        file_path (str): Caminho para o arquivo CSV de entidades MERPY.
    Returns:
        pd.DataFrame: Dataframe de entidades MERPY carregado e validado.
"""
def load_merpy_entities(path_log: str, file_path: str) -> pd.DataFrame: 
    message =   f"Carregando entidades MERPY de: {file_path}"
    log_and_print(path_log, message, "normal")

    try:
        df  =   pd.read_csv(
            file_path,
            dtype={
                'Entity': str,
                'Articles': str,
                'URIs': str
            }
        )
    except Exception as e:
        message_error   =   f"Erro ao carregar entidades MERPY: {str(e)}"
        log_and_print(path_log, message_error, "error")
        raise ValueError(message_error)
    
    required_cols = ['Entity', 'Articles', 'URIs']
    for col in required_cols:
        if col not in df.columns:
            message_error   =   f"Coluna obrigatória não encontrada: {col}"
            log_and_print(path_log, message_error, "error")
            raise ValueError(message_error)
    
    message_info    =   f"- Total de entidades MERPY: {len(df)}"
    log_and_print(path_log, message_info, "info")

    message_ex  =   f"- Exemplo de entidades: {df['Entity'].head(3).tolist()}"
    log_and_print(path_log, message_ex, "normal")
    
    return df

"""
    Objetivo:
        Carrega e valida o dataframe de entidades Stanza.
    Args:
        path_log (str): Caminho para o arquivo de log.
        file_path (str): Caminho para o arquivo CSV de entidades Stanza.
    Returns:
        pd.DataFrame: Dataframe de entidades Stanza carregado e validado.
    Raises:
        ValueError: Se colunas obrigatórias não forem encontradas ou ocorrer erro no carregamento.
"""
def load_stanza_entities(path_log: str, file_path: str) -> pd.DataFrame:
    message =   f"Carregando entidades Stanza de: {file_path}"
    log_and_print(path_log, message, "normal")
    
    try:
        df  =   pd.read_csv(
            file_path,
            dtype={
                'Entity': str,
                'Label': str,
                'Articles': str
            }
        )
    except Exception as e:
        message_error   =   f"Erro ao carregar entidades Stanza: {str(e)}"
        log_and_print(path_log, message_error, "error")
        raise ValueError(message_error)
    
    required_cols = ['Entity', 'Label', 'Articles']
    for col in required_cols:
        if col not in df.columns:
            message_error   =   f"Coluna obrigatória não encontrada: {col}"
            log_and_print(path_log, message_error, "error")
            raise ValueError(message_error)
       
    message_info    =   (
        f"- Total de entidades Stanza: {len(df)}\n"
        f"- Tipos de labels encontrados: {df['Label'].unique().tolist()}"
    )
    log_and_print(path_log, message_info, "info")
    
    return df

# -------------------------------------  PROCESS  ------------------------------------- #
"""
    Objetivo:
        Processa os dados para criar as relações usuário-item.
    Args:
        path_log (str): Caminho para o arquivo de log.
        articles_df (pd.DataFrame): Dataframe de artigos.
        merpy_entities_df (pd.DataFrame): Dataframe de entidades MERPY.
        stanza_entities_df (pd.DataFrame): Dataframe de entidades Stanza.
        path_to_blacklist (str): Caminho para o arquivo de blacklist.
    Returns:
        List[List[str]]: Lista de relações (cada relação é uma lista com: [user_name, item, item_name, rating, year])
"""
def process_data(path_log: str, articles_df: pd.DataFrame, merpy_entities_df: pd.DataFrame, stanza_entities_df: pd.DataFrame, path_to_blacklist: str) -> List[List[str]]:
    log_and_print(path_log, "Iniciando processamento dos dados...", "normal")

    user_item_rating    =   []
    blacklist   =   get_blacklist(path_to_blacklist)

    message =   f"- Artigos na blacklist: {len(blacklist)}"
    log_and_print(path_log, message, "normal")

    #   Pré-processar entidades MERPY
    log_and_print(path_log, "Pré-processando entidades MERPY...", "normal")
    merpy_entities  =   preprocess_merpy_entities(merpy_entities_df)
    message         =   f"- Entidades MERPY válidas: {len(merpy_entities)}"
    log_and_print(path_log, message, "info")

    #   Pré-processar entidades STANZA
    log_and_print(path_log, "Pré-processando entidades Stanza...", "normal")
    stanza_entities =   preprocess_stanza_entities(stanza_entities_df)
    message         =   f"- Entidades Stanza válidas: {len(stanza_entities)}"
    log_and_print(path_log, message, "info")

    #   Combinar todas as entidades
    all_entities    =   pd.concat([merpy_entities, stanza_entities])
    message         =   f"Total de entidades únicas para processamento: {len(all_entities)}"
    log_and_print(path_log, message, "info")

    #   Processar cada artigo
    log_and_print(path_log, "Processando artigos...", "normal")
    articles_processed      =   0
    articles_with_relations =   0

    for _, article in articles_df.iterrows():
        articles_processed  +=  1
        article_id          =   str(article['ID']) if pd.notna(article['ID']) else None
        
        if not article_id or article_id in blacklist:
            continue
            
        #   Obter autores válidos
        authors_str =   str(article['Autores (com e-mails)']) if pd.notna(article['Autores (com e-mails)']) else ''
        authors     =   get_valid_authors(authors_str)
        
        if not authors:
            set_blacklist(path_to_blacklist, article_id)
            continue
            
        #   Obter ano da publicação (já pré-processado na carga)
        pub_year    =   article['year'] if 'year' in article and pd.notna(article['year']) else None
        
        if not pub_year:
            continue
            
        #   Obter entidades do artigo
        entities    =   all_entities[
            all_entities['Articles'].str.contains(article_id, na=False)
        ]
        
        if entities.empty:
            continue
            
        #   Criar relações autor-entidade
        articles_with_relations +=  1
        for author in authors:
            for _, entity in entities.iterrows():
                user_item_rating.append([
                    author,
                    entity['item_id'],
                    entity['item_name'],
                    1,  # rating
                    pub_year
                ])
    
    message_info    =   (
        f"Resumo do processamento:\n"
        f"- Artigos processados: {articles_processed}\n"
        f"- Artigos com relações criadas: {articles_with_relations}\n"
        f"- Relações totais criadas: {len(user_item_rating)}"
    )
    log_and_print(path_log, message_info, "info")
    
    return user_item_rating

"""
    Objetivo:
        Pré-processa entidades do MERPY extraindo IDs e nomes dos URIs.
    Args:
        merpy_df (pd.DataFrame): Dataframe de entidades MERPY.
    Returns:
        pd.DataFrame: Dataframe processado com colunas: 'item_id', 'item_name', 'Articles'.
"""
def preprocess_merpy_entities(merpy_df: pd.DataFrame) -> pd.DataFrame:
    processed = []
    
    for _, row in merpy_df.iterrows():
        articles    =   str(row['Articles']) if pd.notna(row['Articles']) else ''
        entity_name =   str(row['Entity']).strip()
        
        #   Extrair URIs da coluna URIs
        uris    =   str(row['URIs']).split(', ') if pd.notna(row['URIs']) else []
        
        # Processar cada URI
        for uri in uris:
            entity_id, _    =   extract_entity_id_from_uri(uri)
            if entity_id:
                processed.append({
                    'item_id': entity_id,
                    'item_name': entity_name,
                    'Articles': articles
                })
        
        #   Caso não tenha URIs válidos, criar ID baseado no nome
        if not uris and entity_name:
            processed.append({
                'item_id': f"MERPY_{hashlib.md5(entity_name.encode()).hexdigest()[:8]}",
                'item_name': entity_name,
                'Articles': articles
            })
    
    return pd.DataFrame(processed)

"""
    Objetivo:
        Pré-processa entidades do Stanza criando IDs únicos.
    Args:
        stanza_df (pd.DataFrame): Dataframe de entidades Stanza.
    Returns:
        pd.DataFrame: Dataframe processado com colunas: 'item_id', 'item_name', 'Articles'.
"""
def preprocess_stanza_entities(stanza_df: pd.DataFrame) -> pd.DataFrame:
    processed   =   []
    
    for _, row in stanza_df.iterrows():
        articles    =   str(row['Articles']) if pd.notna(row['Articles']) else ''
        entity_name =   str(row['Entity']).strip()
        
        if not entity_name:
            continue
            
        #   Criar ID único combinando Label e hash do nome da entidade
        label       =   str(row['Label']).strip() if pd.notna(row['Label']) else 'UNKNOWN'
        entity_id   =   f"STANZA_{label}_{hashlib.md5(entity_name.encode()).hexdigest()[:8]}"
        
        processed.append({
            'item_id': entity_id,
            'item_name': entity_name,
            'Articles': articles
        })
    
    return pd.DataFrame(processed)

"""
    Objetivo:
        Extrai e valida nomes de autores a partir da string do CSV.
    Args:
        authors_str (str): String contendo a lista de autores.
    Returns:
        List[str]: Lista de nomes de autores válidos.
"""
def get_valid_authors(authors_str: str) -> List[str]:
    
    authors =   []
    
    if not authors_str or not isinstance(authors_str, str):
        return authors
        
    for author in authors_str.split('), '):
        #   Extrair nome do autor (removendo email e parênteses)
        name_part   =   author.split(' (')[0].strip()
        if not name_part:
            continue
            
        #   Formatar nome
        if ',' in name_part:    #   Formato "Sobrenome, Nome"
            last, first =   name_part.split(',', 1)
            name        =   f"{last.strip()} {first.strip()}"
        else:
            name    =   name_part
            
        if valid_names([name]):
            authors.append(name)
    
    return authors

# -------------------------------------  DATASET  ------------------------------------- #
"""
    Objetivo:
        Cria e salva o dataset final.
    Args:
        path_log (str): Caminho para o arquivo de log.
        data (List[List[str]]): Lista de relações (cada relação é uma lista com: [user_name, item, item_name, rating, year])
        path_to_ds (str): Caminho para salvar o dataset final.
"""
def create_final_dataset(path_log: str, data: List[List[str]], path_to_ds: str) -> None:
    if not data:
        log_and_print(path_log, "Nenhum dado para criar o dataset!", "error")
        return
    
    #   Criar DataFrame
    df  =   pd.DataFrame(data, columns=['user_name', 'item', 'item_name', 'rating', 'year'])
    info    =   (
        f"- Relações brutas: {len(df)}\n"
        f"- Autores únicos: {df['user_name'].nunique()}\n"
        f"- Entidades únicas: {df['item'].nunique()}"
    )
    log_and_print(path_log, info, "info")

    #   Agrupar por autor e entidade (somar ratings)
    final_df    =   df.groupby(['user_name', 'item', 'item_name', 'year']).sum().reset_index()
    
    #   Adicionar ID numérico para usuários
    final_df['user']    =   final_df['user_name'].astype('category').cat.codes
    
    #   Ordenar colunas
    final_df    =   final_df[['user', 'user_name', 'item', 'item_name', 'rating', 'year']]
    
    log_and_print(path_log, "Exemplo do dataset final:", "normal")
    message_df = final_df.head(3).to_string()
    log_and_print(path_log, message_df, "normal")

    #   Verificar diretoria de saída
    output_dir = Path(path_to_ds).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    #   Guardar arquivo
    message =   f"Salvando dataset em: {path_to_ds}"
    log_and_print(path_log, message, "normal")
    save_to_csv(final_df, path_to_ds)

    #   Verificar se arquivo foi criado
    if not Path(path_to_ds).exists():
        message_error   =   "Falha ao salvar o arquivo de saída!"
        log_and_print(path_log, message_error, "error")
        raise RuntimeError(message_error)

    message_success =   f"Dataset salvo com sucesso! Tamanho: {Path(path_to_ds).stat().st_size / 1024:.2f} KB"
    log_and_print(path_log, message_success, "success")


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
"""
    Objetivo:
        Função principal que orquestra a criação do dataset.
    Fluxo:
        1. Obtém configurações do projeto
        2. Prepara diretorias e logs
        3. Carrega dados de entrada
        4. Processa relações autor-entidade
        5. Cria e salva dataset final
        6. Gera metadados e subconjuntos
"""
def main() -> None:
    start   =   datetime.now()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.DATASET)
    
    #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_dataset, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_dataset, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 03 DATASET - Criação do Dataset", "title")
    
    try:
        log_and_print(path_log, "Preparando para criação do dataset", "action")

        #   Preparar diretoria
        prepare_dir(cfg)

        metadata    =   (
            f"\nConfigurações carregadas:"
            f"- Artigos CSV: {Path(cfg.path_01_elt_articles_csv_file).absolute()}\n"
            f"- Entidades MERPY: {Path(cfg.path_02_ner_entities_csv_file_merpy).absolute()}\n"
            f"- Entidades Stanza: {Path(cfg.path_02_ner_entities_csv_file).absolute()}\n"
            f"- Saída CSV: {cfg.path_03_dataset_csv_file}\n"
            f"- Blacklist: {Path(cfg.path_03_dataset_blacklist_file).absolute()}"
        )
        log_and_print(path_log, metadata, "info")

        log_and_print(path_log, "Iniciando criação do dataset de recomendações", "action")

        #   1. Verificar e carregar dados de entrada
        print("\nVerificando arquivos de entrada...")
        log_and_print(path_log, "Verificando arquivos de entrada...", "step")
        input_files = {
            'artigos': cfg.path_01_elt_articles_csv_file,
            'entidades_merpy': cfg.path_02_ner_entities_csv_file_merpy,
            'entidades_stanza': cfg.path_02_ner_entities_csv_file_stanza
        }

        for name, path in input_files.items():
            abs_path = Path(path).absolute()
            if not abs_path.exists():
                message_error   =   f"Arquivo não encontrado: {abs_path}"
                log_and_print(path_log, message_error, "error")
                raise FileNotFoundError(message_error)
            
            # print(f"- {name}: {abs_path} ({(abs_path.stat().st_size / 1024):.2f} KB)")
            message_info    =   f"- {name}: {abs_path} ({(abs_path.stat().st_size / 1024):.2f} KB)"
            log_and_print(path_log, message_info, "info")

        #   2. Carregar dados com tratamento de datas
        log_and_print(path_log, "Carregando dados...", "step")
        articles_df         =   load_articles(path_log, cfg.path_01_elt_articles_csv_file)
        merpy_entities_df   =   load_merpy_entities(path_log, cfg.path_02_ner_entities_csv_file_merpy)
        stanza_entities_df  =   load_stanza_entities(path_log, cfg.path_02_ner_entities_csv_file_stanza)

        #   3. Processar dados
        log_and_print(path_log, "Processando relações autor-entidade...", "step")
        user_item_rating    =   process_data(path_log, articles_df, merpy_entities_df, stanza_entities_df, cfg.path_03_dataset_blacklist_file)
        
        if not user_item_rating:
            log_and_print(path_log, "Nenhuma relação autor-entidade foi criada. Verifique:", "error")
            log_and_print(path_log, "- Se os artigos têm autores válidos", "error")
            log_and_print(path_log, "- Se as entidades estão associadas aos artigos corretos", "error")
            log_and_print(path_log, "- Se as datas de publicação estão em formato reconhecível", "error")
            return
        
        #   4. Criar e salvar dataset final
        log_and_print(path_log, "Criando dataset final...", "step")
        create_final_dataset(path_log, user_item_rating, cfg.path_03_dataset_csv_file)

        #   5. Verificar arquivo de saída
        if not Path(cfg.path_03_dataset_csv_file).exists():
            message_error   =   "O arquivo de saída não foi criado!"
            log_and_print(path_log, message_error, "error")
            raise RuntimeError(message_error)
        
        message_success =   f"Dataset criado com sucesso em: {cfg.path_03_dataset_csv_file}"
        log_and_print(path_log, message_success, "success")
        message_info    =   f"Tamanho do arquivo: {(Path(cfg.path_03_dataset_csv_file).stat().st_size / 1024):.2f} KB"
        log_and_print(path_log, message_info, "info")

        #   6. Separar o Dataset pelos prefixos
        log_and_print(path_log, "Criando subconjuntos...", "step")
        process_csv_by_prefix(path_log, cfg.path_03_dataset_csv_file, cfg.dir_03_dataset_separate)

        #   7. Salvar metadados
        metadata = (
            f"Run: python action_1_create_dataset.py\n"
            f"Date: {datetime.now()}\n"
            f"Duration: {datetime.now() - start}\n"
            f"Input articles: {len(articles_df)}\n"
            f"MERPY entities: {len(merpy_entities_df)}\n"
            f"Stanza entities: {len(stanza_entities_df)}\n"
            f"Output relations: {len(user_item_rating)}\n"
            f"Output file: {cfg.path_03_dataset_csv_file}\n"
            f"Subsets Directory: {cfg.dir_03_dataset_separate}"
        )
        save_metadata(cfg.path_03_dataset_info, metadata)

        log_and_print(path_log, "Processo concluído com sucesso!", "success")

        #   Guardar Metadados
        log_close(path_log, metadata)

    except Exception as e:
        log_and_print(path_log,  f"FALHA CRÍTICA: {str(e)}", "error")
        print("Detalhes do erro:")
        traceback.print_exc()
        raise


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()
