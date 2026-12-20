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
import os
import traceback
from pathlib import Path
from datetime import datetime

# Estruturas de dados
import pandas as pd

# Tipagem estática
from typing import Set, Dict, List

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

# -------------------------------------  DATASET  ------------------------------------- #
from utils.u3_dataset.utils_3_0_metadata import save_metadata, save_to_csv


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
def prepare_directories(cfg: MyConfiguration) -> None:
    """Prepara os diretorias necessários para o processo de filtragem"""
    log_and_print(cfg.path_log, "Preparando diretorias...", "step")
    
    # Converter caminhos para absolutos
    cfg.path_03_dataset_merpy_csv = str(Path(cfg.path_03_dataset_merpy_csv).absolute())
    cfg.path_03_dataset_filtered_csv = str(Path(cfg.path_03_dataset_filtered_csv).absolute())
    
    # Criar diretorias se não existirem
    Path(cfg.dir_03_dataset_filtered).mkdir(parents=True, exist_ok=True)
    Path(cfg.dir_03_blacklist_entities).mkdir(parents=True, exist_ok=True)
    
    log_and_print(cfg.path_log, "Diretorias preparados com sucesso", "success")


def load_blacklists(cfg: MyConfiguration) -> Dict[str, Set[str]]:
    """
    Carrega as blacklists de entidades por ontologia
    
    Returns:
        Dict[str, Set[str]]: Dicionário com ontologia como chave e conjunto de entidades como valor
    """
    log_and_print(cfg.path_log, "Carregando blacklists de entidades...", "step")
    
    blacklists = {}
    blacklist_dir = Path(cfg.dir_03_blacklist_entities)
    
    # Verificar se o diretoria existe
    if not blacklist_dir.exists():
        log_and_print(cfg.path_log, f"Diretoria de blacklists não encontrado: {blacklist_dir}", "warning")
        log_and_print(cfg.path_log, "Criando diretoria e continuando sem blacklists...", "info")
        blacklist_dir.mkdir(parents=True, exist_ok=True)
        return blacklists
    
    # Procurar por arquivos de blacklist (ex: hp.txt, doid.txt, etc.)
    blacklist_files = list(blacklist_dir.glob("*.txt"))
    
    if not blacklist_files:
        log_and_print(cfg.path_log, "Nenhum arquivo de blacklist encontrado", "warning")
        log_and_print(cfg.path_log, "O processo continuará sem filtragem", "info")
        return blacklists
    
    # Carregar cada blacklist
    for blacklist_file in blacklist_files:
        ontology = blacklist_file.stem.upper()  # Nome do arquivo sem extensão (ex: "hp")
        
        try:
            with open(blacklist_file, 'r', encoding='utf-8') as f:
                # Ler todas as linhas, remover espaços em branco e ignorar linhas vazias/comentários
                entities = set()
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):  # Ignorar linhas vazias e comentários
                        entities.add(line)
                
                if entities:
                    blacklists[ontology] = entities
                    log_and_print(cfg.path_log, f"  - {ontology}: {len(entities)} entidades carregadas", "info")
                else:
                    log_and_print(cfg.path_log, f"  - {ontology}: arquivo vazio ou apenas linhas em branco/comentários", "warning")
                    
        except Exception as e:
            log_and_print(cfg.path_log, f"Erro ao carregar blacklist {blacklist_file}: {str(e)}", "error")
            continue
    
    total_entities = sum(len(entities) for entities in blacklists.values())
    log_and_print(cfg.path_log, f"Total de entidades na blacklist: {total_entities}", "info")
    
    return blacklists


def load_dataset(path_log: str, file_path: str) -> pd.DataFrame:
    """Carrega o dataset MERPY"""
    log_and_print(path_log, f"Carregar dataset", "step")
    log_and_print(path_log, f"Carregando dataset de: {file_path}", "info")
    # Verificar se o arquivo existe
    if not Path(file_path).exists():
        error_msg = f"Arquivo do dataset não encontrado: {file_path}"
        log_and_print(path_log, error_msg, "error")
        raise FileNotFoundError(error_msg)
    
    try:
        # Carregar o CSV
        df = pd.read_csv(
            file_path,
            dtype={
                'user': 'int32',
                'user_name': 'str',
                'item': 'str',
                'item_name': 'str',
                'rating': 'int32',
                'year': 'int32'
            }
        )
        
        # Verificar colunas obrigatórias
        required_cols = ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            error_msg = f"Colunas obrigatórias não encontradas: {missing_cols}"
            log_and_print(path_log, error_msg, "error")
            raise ValueError(error_msg)
        
        # Criar coluna de ontologia para análise
        df['ontology'] = df['item'].str.split('_').str[0]
        
        log_and_print(path_log, f"Dataset carregado: {len(df)} linhas, {df['item'].nunique()} entidades únicas", "success")
        
        # Mostrar estatísticas por ontologia
        ontology_counts = df['ontology'].value_counts()
        
        log_and_print(path_log, "Distribuição por ontologia:", "info")
        for ontology, count in ontology_counts.items():
            log_and_print(path_log, f"  - {ontology}: {count} entradas", "normal")
        
        return df
        
    except Exception as e:
        error_msg = f"Erro ao carregar dataset: {str(e)}"
        log_and_print(path_log, error_msg, "error")
        raise


"""Filtra o dataset removendo entidades na blacklist"""
""" 
def filter_dataset(path_log: str, df: pd.DataFrame, blacklists: Dict[str, Set[str]]) -> pd.DataFrame:
    
    log_and_print(path_log, "Aplicando filtro de blacklist...", "step")
    
    # Contadores para estatísticas
    total_rows = len(df)
    removed_by_id = 0
    removed_by_name = 0
    
    if not blacklists:
        log_and_print(path_log, "Nenhuma blacklist carregada, retornando dataset original", "info")
        return df
    
    # Criar máscara para filtragem (inicialmente todas as linhas são mantidas - True)
    mask = pd.Series([True] * len(df), index=df.index)
    
    # Para cada linha no dataframe
    for idx, row in df.iterrows():
        item = row['item']
        item_name = row['item_name']
        ontology = row['ontology']
        
        # Verificar se a ontologia está nas blacklists
        if ontology in blacklists:
            blacklisted_entities = blacklists[ontology]
            
            # Verificar se o ID da entidade está na blacklist
            if item in blacklisted_entities:
                mask[idx] = False
                removed_by_id += 1
                continue
            
            # Verificar se o nome da entidade está na blacklist
            if item_name in blacklisted_entities:
                mask[idx] = False
                removed_by_name += 1
    
    # Aplicar a máscara
    filtered_df = df[mask].copy()
    
    # Remover a coluna temporária 'ontology' (se necessário)
    if 'ontology' in filtered_df.columns:
        filtered_df = filtered_df.drop(columns=['ontology'])
    
    # Estatísticas
    total_removed = removed_by_id + removed_by_name
    log_and_print(path_log, f"Estatísticas da filtragem:", "info")
    log_and_print(path_log, f"  - Linhas originais: {total_rows}", "normal")
    log_and_print(path_log, f"  - Linhas removidas por ID: {removed_by_id}", "normal")
    log_and_print(path_log, f"  - Linhas removidas por nome: {removed_by_name}", "normal")
    log_and_print(path_log, f"  - Total removido: {total_removed}", "normal")
    log_and_print(path_log, f"  - Linhas restantes: {len(filtered_df)}", "normal")
    log_and_print(path_log, f"  - Redução: {(total_removed/total_rows*100):.2f}%", "normal")
    
    if total_removed > 0:
        log_and_print(path_log, "Filtragem aplicada com sucesso!", "success")
    else:
        log_and_print(path_log, "Nenhuma linha foi removida (nenhuma entidade na blacklist encontrada)", "warning")
    
    return filtered_df 
"""

def filter_dataset(path_log: str, df: pd.DataFrame, blacklists: Dict[str, Set[str]], remove_lexicons: bool = False, lexicons_to_remove: List[str] = None) -> pd.DataFrame:
    log_and_print(path_log, "Aplicando filtro...", "step")
    
    # Se não há nenhum filtro ativo, retorna imediatamente o dataset original
    if not blacklists and not remove_lexicons:
        log_and_print(path_log, "Nenhum filtro ativo. Retornando dataset original.", "info")
        return df
    
    # Contadores para estatísticas
    total_rows = len(df)
    removed_by_lexicon = 0
    removed_by_id = 0
    removed_by_name = 0
    
    # Normaliza os prefixos para maiúsculas
    if lexicons_to_remove is None:
        lexicons_to_remove = []
    lexicons_to_remove = [lex.upper() for lex in lexicons_to_remove]
    
    # Máscara inicial (todas as linhas mantidas)
    mask = pd.Series([True] * len(df), index=df.index)
    
    # Para cada linha no dataframe
    for idx, row in df.iterrows():
        item = row['item']
        item_name = row['item_name']
        ontology = row.get('ontology', None)
        
        # 1. Filtro por léxico (se ativado)
        if remove_lexicons and ontology and ontology.upper() in lexicons_to_remove:
            mask[idx] = False
            removed_by_lexicon += 1
            continue  # não verifica blacklist
        
        # 2. Filtro por blacklist
        if ontology in blacklists: # Verificar se a ontologia está nas blacklists
            blacklisted_entities = blacklists[ontology]
            # Verificar se o ID da entidade está na blacklist
            if item in blacklisted_entities:
                mask[idx] = False
                removed_by_id += 1
                continue
            # Verificar se o nome da entidade está na blacklist
            if item_name in blacklisted_entities:
                mask[idx] = False
                removed_by_name += 1
                continue
    
    # Aplicar a máscara
    filtered_df = df[mask].copy()
    
    # Remove a coluna auxiliar 'ontology' se existir
    if 'ontology' in filtered_df.columns:
        filtered_df = filtered_df.drop(columns=['ontology'])
    
    # Estatísticas
    total_removed = removed_by_lexicon + removed_by_id + removed_by_name
    log_and_print(path_log, f"Estatísticas da filtragem:", "info")
    log_and_print(path_log, f"  - Linhas originais: {total_rows}", "normal")
    if remove_lexicons:
        log_and_print(path_log, f"  - Removidas por léxico ({', '.join(lexicons_to_remove)}): {removed_by_lexicon}", "normal")
    log_and_print(path_log, f"  - Removidas por ID na blacklist: {removed_by_id}", "normal")
    log_and_print(path_log, f"  - Removidas por nome na blacklist: {removed_by_name}", "normal")
    log_and_print(path_log, f"  - Total removido: {total_removed}", "normal")
    log_and_print(path_log, f"  - Linhas restantes: {len(filtered_df)}", "normal")
    log_and_print(path_log, f"  - Redução: {(total_removed/total_rows*100):.2f}%", "normal")
    
    if total_removed > 0:
        log_and_print(path_log, "Filtragem concluída com sucesso!", "success")
    else:
        log_and_print(path_log, "Nenhuma linha foi removida.", "warning")
    
    return filtered_df



def save_filtered_dataset(path_log: str, df: pd.DataFrame, output_path: str) -> None:
    """Salva o dataset filtrado"""
    log_and_print(path_log, f"Salvando dataset filtrado", "step")
    
    try:
        # Salvar o dataset
        save_to_csv(df, output_path)
        
        # Verificar se o arquivo foi criado
        if Path(output_path).exists():
            file_size = Path(output_path).stat().st_size / 1024  # Tamanho em KB
            log_and_print(path_log, f"Dataset filtrado salvo com sucesso!", "success")
            log_and_print(path_log, f"Tamanho do arquivo: {file_size:.2f} KB", "info")
            
            # Mostrar estatísticas finais
            log_and_print(path_log, f"Estatísticas finais do dataset filtrado:", "info")
            log_and_print(path_log, f"  - Total de linhas: {len(df)}", "normal")
            log_and_print(path_log, f"  - Autores únicos: {df['user'].nunique()}", "normal")
            log_and_print(path_log, f"  - Entidades únicas: {df['item'].nunique()}", "normal")
            log_and_print(path_log, f"Dataset filtrado salvo em: {output_path}", "info")
        else:
            error_msg = "Falha ao salvar o arquivo de saída!"
            log_and_print(path_log, error_msg, "error")
            raise RuntimeError(error_msg)
            
    except Exception as e:
        error_msg = f"Erro ao salvar dataset filtrado: {str(e)}"
        log_and_print(path_log, error_msg, "error")
        raise


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main() -> None:
    """Função principal"""
    start_time = datetime.now()
    
    # Obter configurações
    cfg = MyConfiguration.get_instance(ProjectPhase.DATASET)
    
    # Criar diretoria de logs se não existir
    os.makedirs(cfg.dir_info_dataset, exist_ok=True)
    
    # Configurar logging
    cfg.set_path_log_and_init(cfg.path_log_dataset, start_time)
    path_log = cfg.path_log
    
    log_and_print(path_log, "FASE 03 DATASET - Filtragem por Blacklist", "title")
    
    try:
        log_and_print(path_log, "Iniciando processo de filtragem do dataset", "action")
        
        # 1. Preparar diretorias
        prepare_directories(cfg)
        
        # 2. Carregar blacklists
        blacklists = load_blacklists(cfg)
        
        # 3. Carregar dataset
        df = load_dataset(path_log, cfg.path_03_dataset_merpy_csv)
        
        # 4. Aplicar filtro
        filtered_df = filter_dataset(path_log, df, blacklists, cfg.remove_lexicons, cfg.lexicons_to_remove)
        
        # 5. Salvar dataset filtrado
        save_filtered_dataset(path_log, filtered_df, cfg.path_03_dataset_filtered_csv)
        
        # 6. Salvar metadados
        """ 
        metadata = (
            f"Run: python action_3_filter_dataset.py\n"
            f"Date: {datetime.now()}\n"
            f"Duration: {datetime.now() - start_time}\n"
            f"Original dataset: {cfg.path_03_dataset_merpy_csv}\n"
            f"Filtered dataset: {cfg.path_03_dataset_filtered_csv}\n"
            f"Original rows: {len(df)}\n"
            f"Filtered rows: {len(filtered_df)}\n"
            f"Rows removed: {len(df) - len(filtered_df)}\n"
            f"Rows removed by ID: Verificar logs acima\n"
            f"Rows removed by name: Verificar logs acima\n"
            f"Blacklists loaded: {len(blacklists)}\n"
            f"Total blacklisted entities: {sum(len(entities) for entities in blacklists.values())}"
        ) 
        """
        metadata = (
            f"Run: python action_3_filter_dataset.py\n"
            f"Date: {datetime.now()}\n"
            f"Duration: {datetime.now() - start_time}\n"
            f"Original dataset: {cfg.path_03_dataset_merpy_csv}\n"
            f"Filtered dataset: {cfg.path_03_dataset_filtered_csv}\n"
            f"Original rows: {len(df)}\n"
            f"Filtered rows: {len(filtered_df)}\n"
            f"Rows removed: {len(df) - len(filtered_df)}\n"
            f"Blacklists loaded: {len(blacklists)}\n"
            f"Total blacklisted entities: {sum(len(entities) for entities in blacklists.values())}\n"
            f"Remove lexicons: {cfg.remove_lexicons}\n"
            f"Lexicons to remove: {cfg.lexicons_to_remove}"
        )
        
        save_metadata(cfg.path_03_dataset_info, metadata)
        
        log_and_print(path_log, "Processo de filtragem concluído com sucesso!", "success")
        
        # 7. Fechar log
        log_close(path_log, metadata)
        
    except Exception as e:
        log_and_print(path_log, f"FALHA CRÍTICA: {str(e)}", "error")
        log_and_print(path_log, "Traceback:", "error")
        log_and_print(path_log, traceback.format_exc(), "error")
        raise


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()