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
import os
import re
from datetime import datetime

import pandas as pd

from utils.u0_system.utils_0_1_prints import log_and_print, log_close
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


# ************************************************************************************* #
# ***********************************   FUNÇÕES     *********************************** #
# ************************************************************************************* #

def find_authors_column(df: pd.DataFrame) -> str:
    """
    Procura a coluna que contém os autores de forma flexível.
    Retorna o nome real da coluna ou lança exceção se não encontrar.
    """
    possible_patterns = [
        r'autores\s*\(com\s*e[‑\-]?mails?\)',   # aceita hífen normal ou especial
        r'autores\s*\(com\s*e-mails?\)',
        r'autores\s*\(com\s*e‑mails?\)',
    ]
    # Normalizar nomes das colunas: remover espaços extras, converter para minúsculas
    col_map = {col.strip().lower(): col for col in df.columns}
    
    for pattern in possible_patterns:
        for norm_col, original_col in col_map.items():
            if re.match(pattern, norm_col):
                return original_col
    raise ValueError("Não foi possível encontrar a coluna de autores. Colunas disponíveis: " + ", ".join(df.columns))

def parse_authors(authors_str: str) -> list[tuple[str, str]]:
    """
    Extrai todos os padrões "Nome (email)" de uma string.
    Retorna uma lista de tuplos (nome, email).
    Se o email for "Não disponível" ou vazio, guarda uma string vazia.
    """
    if pd.isna(authors_str) or not authors_str.strip():
        return []

    # Expressão regular: captura o nome (até '(') e o conteúdo dentro dos parênteses
    pattern = r'([^,(]+?)\s*\(([^)]+)\)'
    matches = re.findall(pattern, authors_str)

    authors = []
    for match in matches:
        name = match[0].strip()
        email = match[1].strip()
        # Se o email for "Não disponível", considerar como vazio
        if email.lower() in ("não disponível", "nao disponivel", "none", ""):
            email = ""
        authors.append((name, email))

    return authors


def create_user_articles_df(df_articles: pd.DataFrame) -> pd.DataFrame:
    """
    Cria um DataFrame no formato user_articles a partir do DataFrame de artigos.
    Expande cada autor numa linha separada.
    """
    required_base = ['ID', 'Fonte', 'Título', 'Data de Publicação']
    for col in required_base:
        if col not in df_articles.columns:
            raise ValueError(f"Coluna obrigatória '{col}' não encontrada no CSV.")

    # Encontrar a coluna de autores
    authors_col = find_authors_column(df_articles)
    print(f"Coluna de autores identificada: '{authors_col}'")  # ou usar log

    rows = []
    for _, row in df_articles.iterrows():
        article_id = row['ID']
        source = row['Fonte']
        title = row['Título']
        pub_date = row['Data de Publicação']
        authors_str = row[authors_col]

        authors = parse_authors(authors_str)
        if not authors:
            rows.append({
                'ID': article_id,
                'Fonte': source,
                'Título': title,
                'Autor': "",
                'E-mail': "",
                'Data de Publicação': pub_date
            })
        else:
            for name, email in authors:
                rows.append({
                    'ID': article_id,
                    'Fonte': source,
                    'Título': title,
                    'Autor': name,
                    'E-mail': email,
                    'Data de Publicação': pub_date
                })

    return pd.DataFrame(rows)


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main():
    start = datetime.now()

    # Obter configurações para a fase ELT
    config = MyConfiguration.get_instance(ProjectPhase.ELT)

    # Criar diretoria de logs se necessário
    os.makedirs(config.dir_info_elt, exist_ok=True)

    # Inicializar ficheiro de log específico para esta ação
    config.set_path_log_and_init(config.path_log_elt_4_validate, start)
    path_log = config.path_log

    log_and_print(path_log, "FASE 01 ELT - Ação 4: Criação do user_articles.csv", "title")

    # Verificar se o ficheiro articles.csv existe
    articles_csv = config.path_01_elt_articles_csv_file
    if not os.path.exists(articles_csv):
        log_and_print(path_log, f"ERRO: Ficheiro {articles_csv} não encontrado!", "error")
        return

    log_and_print(path_log, f"Carregando {articles_csv}...", "info")

    # Ler o CSV, garantindo que as colunas são lidas como string
    try:
        df_articles = pd.read_csv(articles_csv, dtype=str, keep_default_na=False)
    except Exception as e:
        log_and_print(path_log, f"Erro ao ler o CSV: {e}", "error")
        return

    log_and_print(path_log, f"Colunas encontradas: {list(df_articles.columns)}", "info")
    
    log_and_print(path_log, f"Total de artigos lidos: {len(df_articles)}", "info")

    # Criar o DataFrame expandido
    log_and_print(path_log, "Processando autores e criando linhas...", "step")
    try:
        df_user = create_user_articles_df(df_articles)
    except ValueError as e:
        log_and_print(path_log, f"Erro nos dados: {e}", "error")
        return

    if df_user.empty:
        log_and_print(path_log, "Nenhum dado foi gerado (verifique o formato da coluna de autores).", "warning")
        return

    # Garantir que o diretoria de destino existe
    os.makedirs(os.path.dirname(config.path_01_elt_user_articles_csv_file), exist_ok=True)

    # Salvar o novo CSV
    try:
        df_user.to_csv(config.path_01_elt_user_articles_csv_file, index=False, encoding='utf-8')
        log_and_print(path_log, f"Ficheiro guardado em: {config.path_01_elt_user_articles_csv_file}", "success")
    except Exception as e:
        log_and_print(path_log, f"Erro ao guardar o CSV: {e}", "error")
        return

    # Estatísticas
    log_and_print(path_log, f"Total de linhas (pares artigo-autor) geradas: {len(df_user)}", "info")
    log_and_print(path_log, "Processo concluído com sucesso!", "success")

    # Guardar metadados
    duration = datetime.now() - start
    metadata = (f'Run: python action_4_validate.py\n'
                f'Data: {datetime.now()}\n'
                f'Duração: {duration}\n')
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()