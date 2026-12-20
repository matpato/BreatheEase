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

import pandas as pd
import numpy as np
from typing import Tuple, Dict
import pickle
import os
import time
import warnings

warnings.filterwarnings("ignore")

from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u6_collaborative.utils_6_12_common import get_seed, build_interaction_matrix


class DataProcessor:

    """
        Inicializa o processador de dados com estratégias corrigidas para grandes datasets
    """
    def __init__(self, config: MyConfiguration):
        self.cfg    =   config
        self.seed   =   get_seed(config)

    """
        Carrega e valida o dataset com filtro por ontologias ativas
    """
    def load_data(self) -> pd.DataFrame:
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A carregar dataset...", "normal")

        #   Carregar dataset original
        df  =   pd.read_csv(self.cfg.path_06_collaborative_interactions_csv_file)

        #   Filtrar por ontologias ativas
        df  =   self.filter_by_active_ontologies(df)

        required_columns    =   ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
        if not all(col in df.columns for col in required_columns):
            message =   f"O dataset deve conter as colunas: {required_columns}"
            log_and_print(path_log, message, "error")
            raise ValueError(message)

        #   Validações adicionais
        message =   f"Dataset após filtro de ontologias: {df.shape}"
        log_and_print(path_log, message, "info")
        message =   f"Utilizadores únicos: {df['user'].nunique()}"
        log_and_print(path_log, message, "info")
        message =   f"Itens únicos: {df['item'].nunique()}"
        log_and_print(path_log, message, "info")
        message =   f"Anos disponíveis: {df['year'].min()} - {df['year'].max()}"
        log_and_print(path_log, message, "info")

        #   Remover entradas inválidas (inclui anos em falta)
        initial_size    =   len(df)
        df  =   df.dropna(subset=['user', 'item', 'rating', 'year'])
        #   Apenas interações positivas
        df  =   df[df['rating'] > 0]
        df  =   df.copy()
        df['year']  =   df['year'].astype(int)

        message =   f"Após limpeza: {len(df)} registos ({len(df)/max(initial_size, 1)*100:.1f}% mantidos)"
        log_and_print(path_log, message, "info")

        return df

    """
        Filtra o dataset mantendo apenas entidades das ontologias ativas
    """
    def filter_by_active_ontologies(self, df: pd.DataFrame) -> pd.DataFrame:
        path_log    =   self.cfg.path_log

        #   Obter ontologias ativas da configuração
        active_lexicons = getattr(self.cfg, 'active_lexicons', [])

        if not active_lexicons:
            log_and_print(path_log, "Nenhuma ontologia ativa definida - carregando todos os itens", "warning")
            return df

        #   Converter para formato usado no dataset (uppercase + underscore)
        active_prefixes = tuple(f"{lexicon.upper()}_" for lexicon in active_lexicons)

        log_and_print(path_log, f"Filtrando por ontologias: {list(active_prefixes)}", "info")

        #   Contar itens antes do filtro
        total_itens_antes = df['item'].nunique()
        total_linhas_antes = len(df)

        #   Aplicar filtro (vetorizado)
        mask = df['item'].astype(str).str.startswith(active_prefixes, na=False)
        df_filtrado = df[mask].copy()

        #   Estatísticas do filtro
        total_itens_depois = df_filtrado['item'].nunique()
        total_linhas_depois = len(df_filtrado)

        message =   (
            f"Filtro de ontologias aplicado:\n"
            f"  Itens antes: {total_itens_antes} | depois: {total_itens_depois} "
            f"({total_itens_depois/max(total_itens_antes, 1)*100:.1f}% mantidos)\n"
            f"  Linhas antes: {total_linhas_antes} | depois: {total_linhas_depois} "
            f"({total_linhas_depois/max(total_linhas_antes, 1)*100:.1f}% mantidas)"
        )
        log_and_print(path_log, message, "info")

        #   Detalhar distribuição por ontologia
        self.log_ontology_distribution(df_filtrado, list(active_prefixes))

        return df_filtrado

    """
        Registra a distribuição de entidades por ontologia
    """
    def log_ontology_distribution(self, df: pd.DataFrame, active_prefixes: list):
        path_log    =   self.cfg.path_log

        distribution = {}
        for prefix in active_prefixes:
            mask = df['item'].str.startswith(prefix, na=False)
            distribution[prefix] = df[mask]['item'].nunique()

        #   Itens que não correspondem a nenhuma ontologia ativa (devem ser zero após o filtro)
        outros_mask = ~df['item'].str.startswith(tuple(active_prefixes), na=False)
        distribution['OUTROS'] = df[outros_mask]['item'].nunique()

        total_items = df['item'].nunique()
        log_and_print(path_log, "Distribuição por ontologia:", "info")
        for ontology, count in distribution.items():
            percentage = (count / total_items * 100) if total_items > 0 else 0
            log_and_print(path_log, f"  {ontology}: {count} itens ({percentage:.1f}%)", "info")

    """
        Analisa a cobertura de ontologias no dataset (não altera o DataFrame recebido)
    """
    def analyze_ontology_coverage(self, df: pd.DataFrame):
        path_log    =   self.cfg.path_log

        #   Extrair prefixos de ontologia dos itens
        def extract_ontology_prefix(item_name):
            if not isinstance(item_name, str):
                return 'UNKNOWN'
            parts = item_name.split('_')
            return parts[0] if len(parts) > 1 else 'NO_PREFIX'

        work = df[['item', 'user', 'rating']].copy()
        work['ontology_prefix'] = work['item'].apply(extract_ontology_prefix)

        #   Estatísticas por ontologia
        ontology_stats = work.groupby('ontology_prefix').agg({
            'item': 'nunique',
            'user': 'nunique',
            'rating': 'count'
        }).rename(columns={
            'item': 'unique_items',
            'user': 'unique_users',
            'rating': 'total_interactions'
        }).sort_values('total_interactions', ascending=False)

        log_and_print(path_log, "Análise de cobertura por ontologia:", "info")
        for ontology, stats in ontology_stats.iterrows():
            message =   (
                f"  {ontology}: {stats['unique_items']} itens, "
                f"{stats['unique_users']} users, "
                f"{stats['total_interactions']} interações"
            )
            log_and_print(path_log, message, "info")

        return ontology_stats

    """
        Filtra iterativamente até todos os utilizadores e itens cumprirem os mínimos
    """
    def iterative_min_filter(self, df: pd.DataFrame, min_user: int, min_item: int, max_iter: int = 50) -> pd.DataFrame:
        for _ in range(max_iter):
            size_before =   len(df)

            user_counts =   df['user'].value_counts()
            df  =   df[df['user'].isin(user_counts[user_counts >= min_user].index)]

            item_counts =   df['item'].value_counts()
            df  =   df[df['item'].isin(item_counts[item_counts >= min_item].index)]

            if len(df) == size_before:
                break
        return df

    """
        Pré-processa os dados com estratégias
    """
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict, Dict]:
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "Iniciando pré-processamento de dados...", "normal")
        start_time  =   time.time()

        #   Análise das ontologias antes do processamento
        self.analyze_ontology_coverage(df)

        use_sampling = self.cfg.use_sampling

        if use_sampling:
            log_and_print(path_log, "Aplicando estratégias de amostragem para dataset grande...", "normal")

            #   1. Amostragem estratificada
            data_sample_ratio   =   self.cfg.data_sample_ratio
            if data_sample_ratio < 1.0:
                df = self.stratified_sampling(df, data_sample_ratio)

            #   2. Filtragem inteligente de utilizadores e itens
            df  =   self.smart_user_item_filtering(df)

            #   3. Limitação inteligente de interações por utilizador
            df  =   self.limit_interactions_per_user(df)

        #   Filtragem final (iterativa: garante os mínimos em utilizadores E itens)
        min_user_interactions   =   self.cfg.min_user_interactions
        min_item_interactions   =   self.cfg.min_item_interactions
        df  =   self.iterative_min_filter(df, min_user_interactions, min_item_interactions)
        df  =   df.copy()

        #   Criar mapeamentos preservando ordem por atividade
        user_counts_final   =   df['user'].value_counts()
        item_counts_final   =   df['item'].value_counts()

        #   Utilizadores ordenados por atividade (mais ativos primeiro)
        user_to_idx =   {user: idx for idx, user in enumerate(user_counts_final.index)}
        #   Itens ordenados por popularidade (mais populares primeiro)
        item_to_idx =   {item: idx for idx, item in enumerate(item_counts_final.index)}

        #   Adicionar índices mapeados
        df['user_idx']  =   df['user'].map(user_to_idx)
        df['item_idx']  =   df['item'].map(item_to_idx)

        #   Verificar conectividade final
        n_pairs =   len(df.drop_duplicates(['user', 'item']))
        statistics  =   (
            f"Estatísticas finais:\n"
            f"Utilizadores: {len(user_to_idx)}\n"
            f"Itens: {len(item_to_idx)}\n"
            f"Interações (linhas): {len(df)}\n"
            f"Pares utilizador-item distintos: {n_pairs}\n"
            f"Densidade: {n_pairs/max(len(user_to_idx)*len(item_to_idx), 1):.6f}\n"
            f"Interações por utilizador (média): {len(df)/max(len(user_to_idx), 1):.2f}\n"
            f"Interações por item (média): {len(df)/max(len(item_to_idx), 1):.2f}\n"
        )
        log_and_print(path_log, statistics, "info")

        #   Criar diretorias necessárias
        os.makedirs(os.path.dirname(self.cfg.path_06_collaborative_processed_data_csv_file), exist_ok=True)
        os.makedirs(os.path.dirname(self.cfg.path_06_collaborative_user_mapping), exist_ok=True)
        os.makedirs(os.path.dirname(self.cfg.path_06_collaborative_item_mapping), exist_ok=True)

        #   Guardar dados processados
        df.to_csv(self.cfg.path_06_collaborative_processed_data_csv_file, index=False)

        #   Guardar mapeamentos
        with open(self.cfg.path_06_collaborative_user_mapping, 'wb') as f:
            pickle.dump(user_to_idx, f)
        with open(self.cfg.path_06_collaborative_item_mapping, 'wb') as f:
            pickle.dump(item_to_idx, f)

        end_time    =   time.time()
        message     =   f"Pré-processamento concluído em {end_time - start_time:.2f} segundos"
        log_and_print(path_log, message, "info")

        return df, user_to_idx, item_to_idx

    """
        Amostragem estratificada que mantém a distribuição temporal e por utilizador
    """
    def stratified_sampling(self, df: pd.DataFrame, sample_ratio: float) -> pd.DataFrame:
        path_log    =   self.cfg.path_log
        message     =   f"Aplicando amostragem estratificada ({sample_ratio*100:.1f}%)..."
        log_and_print(path_log, message, "normal")

        sampled_dfs = []

        #   Amostragem estratificada por ano
        for year in df['year'].unique():
            year_data = df[df['year'] == year]
            year_sample_size = max(1, int(len(year_data) * sample_ratio))

            #   Dentro de cada ano, amostrar de forma equilibrada por utilizador
            if len(year_data) > year_sample_size:
                users_in_year   =   year_data['user'].unique()
                max_users_year  =   max(1, int(len(users_in_year) * sample_ratio))

                #   Selecionar utilizadores com mais interações nesse ano
                user_counts     =   year_data['user'].value_counts()
                selected_users  =   user_counts.head(max_users_year).index

                #   Amostrar das interações destes utilizadores
                year_filtered   =   year_data[year_data['user'].isin(selected_users)]
                if len(year_filtered) > year_sample_size:
                    year_sample =   year_filtered.sample(n=year_sample_size, random_state=self.seed)
                else:
                    year_sample = year_filtered
            else:
                year_sample =   year_data

            sampled_dfs.append(year_sample)

        result  =   pd.concat(sampled_dfs, ignore_index=True)
        message =   f"Amostragem estratificada: {len(df)} -> {len(result)} interações"
        log_and_print(path_log, message, "success")
        return result

    """
        Filtragem inteligente de utilizadores e itens que preserva conectividade
    """
    def smart_user_item_filtering(self, df: pd.DataFrame) -> pd.DataFrame:
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "Aplicando filtragem inteligente de utilizadores e itens...", "normal")

        min_user_interactions   =   self.cfg.min_user_interactions
        min_item_interactions   =   self.cfg.min_item_interactions
        max_users               =   self.cfg.max_users
        max_items               =   self.cfg.max_items

        #   Processo iterativo até convergir
        prev_size       =   -1
        current_size    =   len(df)
        iteration       =   0

        while prev_size != current_size and iteration < 20:
            prev_size   =   current_size
            iteration   +=  1

            #   Filtrar utilizadores
            user_counts =   df['user'].value_counts()
            valid_users =   user_counts[user_counts >= min_user_interactions]

            #   Se há demasiados utilizadores, selecionar os mais ativos
            if len(valid_users) > max_users:
                valid_users =   valid_users.head(max_users)

            df = df[df['user'].isin(valid_users.index)]

            #   Filtrar itens
            item_counts =   df['item'].value_counts()
            valid_items =   item_counts[item_counts >= min_item_interactions]

            #   Se há demasiados itens, selecionar os mais populares
            if len(valid_items) > max_items:
                valid_items =   valid_items.head(max_items)

            df  =   df[df['item'].isin(valid_items.index)]

            current_size    =   len(df)
            message =   (
                f"Iteração {iteration}: {current_size} interações, "
                f"{df['user'].nunique()} utilizadores, {df['item'].nunique()} itens"
            )
            log_and_print(path_log, message, "info")

        return df

    """
        Limita interações por utilizador: mantém as 70% mais recentes + amostra das antigas
        (vetorizado)
    """
    def limit_interactions_per_user(self, df: pd.DataFrame) -> pd.DataFrame:
        path_log    =   self.cfg.path_log

        max_interactions    =   self.cfg.max_interactions_per_user
        log_and_print(path_log, f"Limitando interações por utilizador a {max_interactions}...", "normal")

        recent_portion  =   int(max_interactions * 0.7)
        old_portion     =   max_interactions - recent_portion

        work    =   df.sort_values('year', kind='stable').copy()
        counts  =   work.groupby('user')['user'].transform('size')
        #   Posição a contar do fim (0 = mais recente)
        from_end    =   work.groupby('user').cumcount(ascending=False)

        keep_all    =   counts <= max_interactions
        is_recent   =   from_end < recent_portion

        #   Amostra aleatória (reprodutível) das interações antigas
        rng         =   np.random.default_rng(self.seed)
        work['_rand']   =   rng.random(len(work))
        old_mask    =   (~keep_all) & (~is_recent)
        old_rank    =   work[old_mask].groupby('user')['_rand'].rank(method='first')

        keep    =   keep_all | (~keep_all & is_recent)
        keep.loc[old_rank.index[old_rank <= old_portion]]   =   True

        result  =   work[keep].drop(columns=['_rand']).reset_index(drop=True)
        message =   f"Limitação de interações: {len(df)} -> {len(result)}"
        log_and_print(path_log, message, "info")
        return result

    """
        Cria matriz de interação utilizador-item (duplicados somados)
    """
    def create_interaction_matrix(self, df: pd.DataFrame, n_users: int, n_items: int) -> np.ndarray:
        return build_interaction_matrix(df, n_users, n_items, dtype=np.float64)


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    processor = DataProcessor(cfg)
    df = processor.load_data()
    log_and_print(path_log, f"Dados originais: {df.shape}", "info")

    df_processed, user_mapping, item_mapping = processor.preprocess_data(df)
    message =   (
        f"Dados processados: {df_processed.shape}\n"
        f"Mapeamento de utilizadores: {len(user_mapping)} utilizadores\n"
        f"Mapeamento de itens: {len(item_mapping)} itens"
    )
    log_and_print(path_log, message, "info")

    #   Criar e mostrar matriz de interação
    n_users =   len(user_mapping)
    n_items =   len(item_mapping)

    interaction_matrix  =   processor.create_interaction_matrix(df_processed, n_users, n_items)
    message =   (
        f"Matriz de interação: {interaction_matrix.shape}\n"
        f"Entradas não nulas: {np.count_nonzero(interaction_matrix)}"
    )
    log_and_print(path_log, message, "info")

    #   Análise de qualidade
    sparsity    =   1 - (np.count_nonzero(interaction_matrix) / (n_users * n_items))
    log_and_print(path_log, f"Esparsidade: {sparsity:.4f}", "normal")

    user_activity   =   np.sum(interaction_matrix > 0, axis=1)
    item_popularity =   np.sum(interaction_matrix > 0, axis=0)

    message =   (
        f"Atividade de utilizadores - Média: {np.mean(user_activity):.2f}, "
        f"Mediana: {np.median(user_activity):.2f}\n"
        f"Popularidade de itens - Média: {np.mean(item_popularity):.2f}, "
        f"Mediana: {np.median(item_popularity):.2f}"
    )
    log_and_print(path_log, message, "info")

if __name__ == "__main__":
    main()
