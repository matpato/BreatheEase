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
from sklearn.model_selection import train_test_split
from typing import Tuple
import os

from utils.u6_collaborative.utils_6_0_data_processor import DataProcessor
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import get_seed


class DataSplitter:
    """
        Inicializa o divisor de dados.

        Suporta três modos de divisão, configuráveis via config.ini:

        - 'temporal'       : divisão por ano individual.
                             Utilizadores com vários anos: treino = anos anteriores ao penúltimo;
                             50% do penúltimo ano -> validação (os outros 50% vão para treino);
                             70% do último ano -> teste (os outros 30% vão para treino).
                             Utilizadores de um só ano: 80% treino / 20% teste.

        - 'temporal_group' : igual, mas com grupos de N anos (year_group_size).

        - 'random'         : divisão aleatória por utilizador, ignorando o ano.

        Em todos os modos é aplicada a remoção de data leakage: quaisquer pares (user, item)
        presentes no treino são removidos do teste.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg    =   config
        self.seed   =   get_seed(config)
        self.rng    =   np.random.default_rng(self.seed)

    # =========================================================================
    # REMOÇÃO DE LEAKAGE (comum aos 3 modos)
    # =========================================================================

    def remove_train_leakage(self, train_df: pd.DataFrame,
                              test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove do conjunto de teste quaisquer pares (user, item) que já existam
        no conjunto de treino.
        """
        path_log    =   self.cfg.path_log

        if len(train_df) == 0 or len(test_df) == 0:
            log_and_print(
                path_log,
                f"AVISO: conjunto vazio antes da remoção de leakage "
                f"(treino: {len(train_df):,}, teste: {len(test_df):,}).",
                "warning"
            )
            return test_df

        train_pairs     =   pd.MultiIndex.from_frame(train_df[['user', 'item']])
        test_pairs      =   pd.MultiIndex.from_frame(test_df[['user', 'item']])
        mask_leakage    =   np.asarray(test_pairs.isin(train_pairs))

        n_removed   =   int(mask_leakage.sum())
        test_clean  =   test_df[~mask_leakage].copy()

        pct =   n_removed / max(len(test_df), 1) * 100
        message =   (
            f"Remoção de leakage treino→teste:\n"
            f"  Pares (user,item) removidos do teste : {n_removed:,} ({pct:.1f}%)\n"
            f"  Tamanho do teste antes : {len(test_df):,} linhas\n"
            f"  Tamanho do teste depois: {len(test_clean):,} linhas"
        )
        log_and_print(path_log, message, "info")

        if len(test_clean) == 0:
            log_and_print(path_log, "AVISO: conjunto de teste ficou vazio após remoção de leakage!", "error")

        return test_clean

    # =========================================================================
    # MODO 1 — temporal (ano individual)
    # =========================================================================

    def temporal_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "Modo de divisão: TEMPORAL (ano individual)", "normal")

        df_sorted   =   df.sort_values(['year', 'user'], kind='stable').reset_index(drop=True)

        years   =   sorted(df_sorted['year'].unique())
        log_and_print(path_log, f"Anos disponíveis: {years}", "info")

        user_years          =   df_sorted.groupby('user')['year'].agg(['min', 'max', 'nunique']).reset_index()
        multi_year_users    =   user_years[user_years['nunique'] >= 2]['user'].tolist()
        single_year_users   =   user_years[user_years['nunique'] == 1]['user'].tolist()

        log_and_print(path_log, f"Utilizadores multi-ano: {len(multi_year_users):,}", "info")
        log_and_print(path_log, f"Utilizadores mono-ano : {len(single_year_users):,}", "info")

        if len(years) < 3 or len(multi_year_users) <= 100:
            log_and_print(path_log, "Dados temporais insuficientes → a usar divisão aleatória", "info")
            return self.random_split(df_sorted)

        cutoff_year_test    =   years[-1]
        cutoff_year_val     =   years[-2]

        train_dfs, val_dfs, test_dfs    =   [], [], []
        by_user =   {user: data for user, data in df_sorted.groupby('user', sort=False)}

        #   Utilizadores multi-ano
        for user in multi_year_users:
            user_data   =   by_user[user]

            user_train  =   user_data[user_data['year'] < cutoff_year_val]

            user_val_pool   =   user_data[user_data['year'] == cutoff_year_val]
            if len(user_val_pool) > 1:
                user_val    =   user_val_pool.sample(frac=0.5, random_state=self.seed)
                user_train  =   pd.concat([user_train, user_val_pool.drop(user_val.index)])
            else:
                user_val    =   pd.DataFrame()
                user_train  =   pd.concat([user_train, user_val_pool])

            user_test_pool  =   user_data[user_data['year'] == cutoff_year_test]
            if len(user_test_pool) > 1:
                user_test   =   user_test_pool.sample(frac=0.7, random_state=self.seed)
                user_train  =   pd.concat([user_train, user_test_pool.drop(user_test.index)])
            else:
                user_test   =   user_test_pool

            #   Garantir pelo menos uma interação de treino
            if len(user_train) == 0 and len(user_test) > 1:
                user_train  =   user_test.iloc[:1].copy()
                user_test   =   user_test.iloc[1:].copy()
            elif len(user_train) == 0 and len(user_val) > 0:
                user_train  =   user_val.iloc[:1].copy() if len(user_val) > 1 else user_val.copy()
                user_val    =   user_val.iloc[1:] if len(user_val) > 1 else pd.DataFrame()

            if len(user_train) > 0:
                train_dfs.append(user_train)
            if len(user_val) > 0:
                val_dfs.append(user_val)
            if len(user_test) > 0:
                test_dfs.append(user_test)

        #   Utilizadores mono-ano
        for user in single_year_users:
            user_data   =   by_user[user]
            if len(user_data) > 2:
                u_train, u_test =   train_test_split(user_data, test_size=0.2, random_state=self.seed)
                train_dfs.append(u_train)
                if len(u_test) > 0:
                    test_dfs.append(u_test)
            else:
                train_dfs.append(user_data)

        train_df    =   pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
        val_df      =   pd.concat(val_dfs,   ignore_index=True) if val_dfs   else pd.DataFrame()
        test_df     =   pd.concat(test_dfs,  ignore_index=True) if test_dfs  else pd.DataFrame()

        self._log_overlap(train_df, val_df, test_df)
        train_df, test_df = self._fix_low_overlap(train_df, test_df)

        #   Remover leakage
        test_df =   self.remove_train_leakage(train_df, test_df)

        self._log_split_summary("TEMPORAL", train_df, val_df, test_df)
        return train_df, val_df, test_df

    # =========================================================================
    # MODO 2 — temporal_group (intervalos de N anos)
    # =========================================================================

    def temporal_group_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path_log        =   self.cfg.path_log
        group_size      =   self.cfg.year_group_size

        log_and_print(
            path_log,
            f"Modo de divisão: TEMPORAL_GROUP (grupos de {group_size} anos)",
            "normal"
        )

        df_sorted   =   df.sort_values(['year', 'user'], kind='stable').reset_index(drop=True)

        years       =   sorted(df_sorted['year'].unique())
        min_year    =   years[0]
        max_year    =   years[-1]

        #   Criar limites dos grupos
        group_bins  =   list(range(min_year, max_year + group_size + 1, group_size))
        group_labels=   [f"{b}–{min(b + group_size - 1, max_year)}" for b in group_bins[:-1]]

        if len(group_labels) < 2:
            log_and_print(
                path_log,
                f"Apenas {len(group_labels)} grupo(s) com group_size={group_size} "
                f"→ a reduzir group_size para 1 (modo temporal normal)",
                "warning"
            )
            return self.temporal_split(df)

        #   Atribuir grupo a cada linha
        df_sorted['_year_group'] = pd.cut(
            df_sorted['year'],
            bins=group_bins,
            labels=group_labels,
            right=False
        ).astype(str)

        last_group          =   group_labels[-1]
        penultimate_group   =   group_labels[-2] if len(group_labels) >= 2 else None
        train_groups        =   group_labels[:-2] if len(group_labels) > 2 else []

        log_and_print(path_log, f"Grupos criados     : {group_labels}", "info")
        log_and_print(path_log, f"Grupo de treino    : {train_groups}", "info")
        log_and_print(path_log, f"Grupo de validação : {penultimate_group}", "info")
        log_and_print(path_log, f"Grupo de teste     : {last_group}", "info")

        #   Identificar utilizadores por grupo
        user_groups =   df_sorted.groupby('user')['_year_group'].apply(set).reset_index()
        user_groups.columns =   ['user', 'groups']

        multi_group_users   =   user_groups[
            user_groups['groups'].apply(lambda g: len(g) >= 2)
        ]['user'].tolist()
        single_group_users  =   user_groups[
            user_groups['groups'].apply(lambda g: len(g) == 1)
        ]['user'].tolist()

        log_and_print(path_log, f"Utilizadores multi-grupo : {len(multi_group_users):,}", "info")
        log_and_print(path_log, f"Utilizadores mono-grupo  : {len(single_group_users):,}", "info")

        train_dfs, val_dfs, test_dfs    =   [], [], []
        by_user =   {user: data for user, data in df_sorted.groupby('user', sort=False)}

        #   Utilizadores com dados em múltiplos grupos
        for user in multi_group_users:
            user_data   =   by_user[user]

            u_train =   user_data[user_data['_year_group'].isin(train_groups)]

            #   Validação: 50% do penúltimo grupo
            u_val_pool  =   user_data[user_data['_year_group'] == penultimate_group] if penultimate_group else pd.DataFrame()
            if len(u_val_pool) > 1:
                u_val   =   u_val_pool.sample(frac=0.5, random_state=self.seed)
                u_train =   pd.concat([u_train, u_val_pool.drop(u_val.index)])
            else:
                u_val   =   pd.DataFrame()
                u_train =   pd.concat([u_train, u_val_pool]) if len(u_val_pool) > 0 else u_train

            #   Teste: 70% do último grupo
            u_test_pool =   user_data[user_data['_year_group'] == last_group]
            if len(u_test_pool) > 1:
                u_test  =   u_test_pool.sample(frac=0.7, random_state=self.seed)
                u_train =   pd.concat([u_train, u_test_pool.drop(u_test.index)])
            else:
                u_test  =   u_test_pool

            #   Garantir pelo menos uma interação de treino
            if len(u_train) == 0 and len(u_test) > 1:
                u_train =   u_test.iloc[:1].copy()
                u_test  =   u_test.iloc[1:].copy()
            elif len(u_train) == 0 and len(u_val) > 0:
                u_train =   u_val.iloc[:1].copy() if len(u_val) > 1 else u_val.copy()
                u_val   =   u_val.iloc[1:] if len(u_val) > 1 else pd.DataFrame()

            if len(u_train) > 0:
                train_dfs.append(u_train)
            if len(u_val) > 0:
                val_dfs.append(u_val)
            if len(u_test) > 0:
                test_dfs.append(u_test)

        #   Utilizadores com dados num único grupo
        for user in single_group_users:
            user_data   =   by_user[user]
            user_grp    =   list(user_data['_year_group'].unique())[0]

            if user_grp == last_group and len(user_data) > 2:
                u_train, u_test =   train_test_split(user_data, test_size=0.2, random_state=self.seed)
                train_dfs.append(u_train)
                if len(u_test) > 0:
                    test_dfs.append(u_test)
            else:
                train_dfs.append(user_data)

        train_df    =   pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
        val_df      =   pd.concat(val_dfs,   ignore_index=True) if val_dfs   else pd.DataFrame()
        test_df     =   pd.concat(test_dfs,  ignore_index=True) if test_dfs  else pd.DataFrame()

        #   Remover a coluna auxiliar
        for dframe in [train_df, val_df, test_df]:
            if '_year_group' in dframe.columns:
                dframe.drop(columns=['_year_group'], inplace=True)

        self._log_overlap(train_df, val_df, test_df)

        #   Remover leakage
        test_df =   self.remove_train_leakage(train_df, test_df)

        self._log_split_summary("TEMPORAL_GROUP", train_df, val_df, test_df)
        return train_df, val_df, test_df

    # =========================================================================
    # MODO 3 — random (ignora o ano)
    # =========================================================================

    def random_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path_log        =   self.cfg.path_log
        test_size       =   self.cfg.test_size
        validation_split=   self.cfg.validation_split

        log_and_print(path_log, "Modo de divisão: RANDOM (ignora o ano)", "normal")

        train_dfs, val_dfs, test_dfs    =   [], [], []

        for user, user_data in df.groupby('user', sort=False):

            if len(user_data) >= 3:
                u_train, u_temp =   train_test_split(
                    user_data,
                    test_size=test_size + validation_split,
                    random_state=self.seed
                )

                #   Só é possível separar validação de teste se u_temp tiver >= 3 linhas.
                if len(u_temp) >= 3:
                    val_size    =   validation_split / (test_size + validation_split)
                    u_val, u_test   =   train_test_split(
                        u_temp,
                        test_size=1 - val_size,
                        random_state=self.seed
                    )
                else:
                    u_val   =   pd.DataFrame()
                    u_test  =   u_temp

                train_dfs.append(u_train)
                if len(u_val) > 0:
                    val_dfs.append(u_val)
                test_dfs.append(u_test)

            elif len(user_data) == 2:
                train_dfs.append(user_data.iloc[:1])
                test_dfs.append(user_data.iloc[1:])
            else:
                train_dfs.append(user_data)

        train_df    =   pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
        val_df      =   pd.concat(val_dfs,   ignore_index=True) if val_dfs   else pd.DataFrame()
        test_df     =   pd.concat(test_dfs,  ignore_index=True) if test_dfs  else pd.DataFrame()

        test_df =   self.remove_train_leakage(train_df, test_df)

        self._log_split_summary("RANDOM", train_df, val_df, test_df)
        return train_df, val_df, test_df

    # =========================================================================
    # UTILITÁRIOS INTERNOS
    # =========================================================================

    def _log_overlap(self, train_df: pd.DataFrame,
                     val_df: pd.DataFrame,
                     test_df: pd.DataFrame) -> None:
        """Regista a sobreposição de utilizadores entre os conjuntos."""
        path_log    =   self.cfg.path_log

        if len(train_df) == 0 or len(test_df) == 0:
            return

        train_users =   set(train_df['user'].unique())
        test_users  =   set(test_df['user'].unique())
        overlap     =   len(train_users & test_users)

        msg =   (
            f"Sobreposição utilizadores treino↔teste: "
            f"{overlap}/{len(test_users)} ({overlap/max(len(test_users),1)*100:.1f}%)"
        )
        log_and_print(path_log, msg, "info")

        if len(val_df) > 0:
            val_users   =   set(val_df['user'].unique())
            ov_val      =   len(train_users & val_users)
            msg_val =   (
                f"Sobreposição utilizadores treino↔validação: "
                f"{ov_val}/{len(val_users)} ({ov_val/max(len(val_users),1)*100:.1f}%)"
            )
            log_and_print(path_log, msg_val, "info")

        if overlap < len(test_users) * 0.5:
            log_and_print(
                path_log,
                "AVISO: sobreposição treino↔teste abaixo de 50% — verifique a configuração do split",
                "warning"
            )

    def _fix_low_overlap(self, train_df: pd.DataFrame,
                          test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Corrige sobreposição insuficiente entre treino e teste, movendo (50%, com semente)
        as interações de utilizadores ausentes do treino. Apenas chamado pelo modo temporal.
        """
        path_log    =   self.cfg.path_log

        if len(train_df) == 0 or len(test_df) == 0:
            return train_df, test_df

        train_users =   set(train_df['user'].unique())
        test_users  =   set(test_df['user'].unique())
        missing     =   test_users - train_users

        if len(missing) == 0 or len(missing) < len(test_users) * 0.5:
            return train_df, test_df

        log_and_print(
            path_log,
            f"Sobreposição insuficiente — a corrigir {len(missing)} utilizadores órfãos",
            "normal"
        )

        is_orphan   =   test_df['user'].isin(missing).to_numpy()
        move        =   is_orphan & (self.rng.random(len(test_df)) < 0.5)

        train_df    =   pd.concat([train_df, test_df[move]], ignore_index=True)
        test_df     =   test_df[~move].reset_index(drop=True)

        return train_df, test_df

    def _log_split_summary(self, mode: str,
                            train_df: pd.DataFrame,
                            val_df:   pd.DataFrame,
                            test_df:  pd.DataFrame) -> None:
        """Regista o resumo final da divisão."""
        path_log    =   self.cfg.path_log

        def _fmt(dframe):
            if len(dframe) == 0:
                return "0 linhas (vazio)"
            return (
                f"{len(dframe):,} linhas | "
                f"{dframe['user'].nunique():,} utilizadores | "
                f"{dframe['item'].nunique():,} itens"
            )

        message =   (
            f"=== Divisão [{mode}] concluída ===\n"
            f"  Treino    : {_fmt(train_df)}\n"
            f"  Validação : {_fmt(val_df)}\n"
            f"  Teste     : {_fmt(test_df)}"
        )
        log_and_print(path_log, message, "info")

        #   Teto de recall: fração das interações de teste em itens vistos no treino
        if len(train_df) > 0 and len(test_df) > 0:
            train_items =   set(train_df['item'].unique())
            reachable   =   test_df['item'].isin(train_items).mean()
            log_and_print(
                path_log,
                f"Interações de teste em itens presentes no treino: {reachable*100:.1f}% "
                f"(itens só vistos no teste são inalcançáveis por qualquer modelo)",
                "info"
            )

    # =========================================================================
    # GUARDAR SPLITS
    # =========================================================================

    def save_splits(self, train_df: pd.DataFrame,
                    val_df:   pd.DataFrame,
                    test_df:  pd.DataFrame) -> None:
        """Guarda os conjuntos de treino, validação e teste em CSV."""
        path_log    =   self.cfg.path_log

        train_dir   =   os.path.dirname(self.cfg.path_06_collaborative_train_csv_file)
        os.makedirs(train_dir, exist_ok=True)

        train_df.to_csv(self.cfg.path_06_collaborative_train_csv_file, index=False)
        test_df.to_csv(self.cfg.path_06_collaborative_test_csv_file,   index=False)

        val_path    =   self.cfg.path_06_collaborative_train_csv_file.replace('train.csv', 'validation.csv')
        if len(val_df) > 0:
            val_df.to_csv(val_path, index=False)
            log_and_print(path_log, f"Validação guardada em: {val_path}", "success")
        elif os.path.exists(val_path):
            #   Evita ficar um validation.csv antigo de uma execução anterior
            os.remove(val_path)

        log_and_print(
            path_log,
            f"Treino guardado em : {self.cfg.path_06_collaborative_train_csv_file}\n"
            f"Teste guardado em  : {self.cfg.path_06_collaborative_test_csv_file}",
            "success"
        )

    # =========================================================================
    # MÉTODOS HERDADOS (mantidos para compatibilidade)
    # =========================================================================

    def force_user_overlap(self, test_df: pd.DataFrame,
                            train_df: pd.DataFrame,
                            min_overlap: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        return self._fix_low_overlap(train_df, test_df)

    def temporal_split_single_year(self, df: pd.DataFrame,
                                    test_size: float,
                                    validation_split: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return self.random_split(df)

    def ensure_user_coverage(self, train_df: pd.DataFrame,
                              val_df: pd.DataFrame,
                              test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log
        train_users =   set(train_df['user'].unique())

        val_orphaned    =   val_df[~val_df['user'].isin(train_users)]
        val_df          =   val_df[val_df['user'].isin(train_users)]

        test_orphaned   =   test_df[~test_df['user'].isin(train_users)]
        test_df         =   test_df[test_df['user'].isin(train_users)]

        if len(val_orphaned) > 0:
            log_and_print(path_log, f"Movendo {len(val_orphaned)} interações órfãs da validação para o teste", "normal")
            test_df =   pd.concat([test_df, val_orphaned], ignore_index=True)

        if len(test_orphaned) > 0:
            log_and_print(path_log, f"Removendo {len(test_orphaned)} interações órfãs do teste", "normal")

        return val_df, test_df


# =============================================================================
# MAIN
# =============================================================================

def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    splitter    =   DataSplitter(cfg)

    #   Carregar dados processados
    processed_path  =   cfg.path_06_collaborative_processed_data_csv_file
    if not os.path.exists(processed_path):
        log_and_print(path_log, "Dados processados não encontrados. A executar processamento...", "info")
        processor   =   DataProcessor(cfg)
        df          =   processor.load_data()
        df, _, _    =   processor.preprocess_data(df)
    else:
        df  =   pd.read_csv(processed_path)
        log_and_print(path_log, f"Dados carregados: {df.shape}", "success")

    #   Seleccionar o modo de divisão via config.ini
    split_method    =   cfg.split_method
    log_and_print(path_log, f"Método de divisão configurado: '{split_method}'", "normal")

    if split_method == 'temporal':
        train_df, val_df, test_df   =   splitter.temporal_split(df)

    elif split_method == 'temporal_group':
        train_df, val_df, test_df   =   splitter.temporal_group_split(df)

    elif split_method == 'random':
        train_df, val_df, test_df   =   splitter.random_split(df)

    else:
        log_and_print(
            path_log,
            f"Método de divisão desconhecido: '{split_method}'. "
            f"Valores aceites: 'temporal', 'temporal_group', 'random'. "
            f"A usar 'temporal' como padrão.",
            "warning"
        )
        train_df, val_df, test_df   =   splitter.temporal_split(df)

    #   Modo de produção: treinar com TODOS os dados
    if getattr(cfg, 'final_fit', False):
        log_and_print(
            path_log,
            "MODO final_fit ATIVO: train.csv vai conter TODOS os dados (treino+validação+teste). "
            "As métricas de avaliação deixam de ser válidas nesta execução.",
            "warning"
        )
        train_df    =   df.copy()

    #   Guardar
    splitter.save_splits(train_df, val_df, test_df)

    #   Verificação final de sobreposição
    if len(train_df) > 0 and len(test_df) > 0:
        train_users =   set(train_df['user'].unique())
        test_users  =   set(test_df['user'].unique())
        overlap     =   len(train_users & test_users)
        log_and_print(
            path_log,
            f"Utilizadores comuns treino↔teste: {overlap}/{len(test_users)} ({overlap/len(test_users)*100:.1f}%)",
            "info"
        )


if __name__ == "__main__":
    main()
