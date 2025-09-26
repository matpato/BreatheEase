import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import configparser
from typing import Tuple, List, Dict
import os

from utils.u6_collaborative.utils_6_0_data_processor import DataProcessor
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print


class DataSplitter:
    """
        Inicializa o divisor de dados
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

    """
        Divisão temporal corrigida que garante sobreposição adequada de utilizadores
    """
    def temporal_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log
        message     =   "Aplicando divisão temporal com sobreposição garantida..."
        log_and_print(path_log, message, "normal")

        test_size           =   self.cfg.test_size 
        validation_split    =   self.cfg.validation_split
        
        #   Ordenar por ano e depois por utilizador para consistência
        df_sorted   =   df.sort_values(['year', 'user']).reset_index(drop=True)
        
        years   =   sorted(df_sorted['year'].unique())
        log_and_print(path_log, f"Anos disponíveis: {years}", "info")
        
        #   ESTRATÉGIA: Garantir sobreposição de utilizadores
        #       Usa divisão híbrida e não puramente temporal
        
        #   1. Identificar utilizadores ativos em múltiplos anos
        user_years          =   df_sorted.groupby('user')['year'].agg(['min', 'max', 'nunique']).reset_index()
        multi_year_users    =   user_years[user_years['nunique'] >= 2]['user'].tolist()
        
        message =   f"Utilizadores com dados em múltiplos anos: {len(multi_year_users)}"
        log_and_print(path_log, message, "info")

        if len(years) >= 3 and len(multi_year_users) > 100:
            #   Para utilizadores multi-ano, colocar dados antigos no treino e recentes no teste
            train_dfs   =   []
            val_dfs     =   []
            test_dfs    =   []
        
            #   Divisão temporal para utilizadores multi-ano
            cutoff_year_test    =   years[-1]  #  Último ano para teste
            cutoff_year_val     =   years[-2] if len(years) > 2 else years[-1]

            for user in multi_year_users:
                user_data   =   df_sorted[df_sorted['user'] == user].copy()
                
                #   Treino: Anos anteriores ao penúltimo
                user_train  =   user_data[user_data['year'] < cutoff_year_val]
                
                #   Validação: Penúltimo ano (amostra)
                user_val_pool   =   user_data[user_data['year'] == cutoff_year_val]
                if len(user_val_pool) > 1:
                    user_val    =   user_val_pool.sample(frac=0.5, random_state=42)
                    user_train  =   pd.concat([user_train, user_val_pool.drop(user_val.index)])
                else:
                    user_val    =   pd.DataFrame()
                    user_train  =   pd.concat([user_train, user_val_pool])
                
                #   Teste: Último ano (amostra)
                user_test_pool  =   user_data[user_data['year'] == cutoff_year_test]
                if len(user_test_pool) > 1:
                    user_test   =   user_test_pool.sample(frac=0.7, random_state=42)
                    user_train  =   pd.concat([user_train, user_test_pool.drop(user_test.index)])
                else:
                    user_test   =   user_test_pool
                
                #   Garantir que cada utilizador tem pelo menos uma interação no treino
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
            
            #   Utilizadores com apenas um ano -> colocar maioritariamente no treino
            single_year_users   =   user_years[user_years['nunique'] == 1]['user'].tolist()
            for user in single_year_users:
                user_data   =   df_sorted[df_sorted['user'] == user]
                if len(user_data) > 2:
                    #   Maioria no treino, alguns no teste
                    user_train, user_temp   =   train_test_split(
                        user_data, test_size=0.2, random_state=42
                    )
                    train_dfs.append(user_train)
                    if len(user_temp) > 0:
                        test_dfs.append(user_temp)
                else:
                    #   Poucos dados -> colocar no treino
                    train_dfs.append(user_data)
            
            train_df    =   pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
            val_df      =   pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()
            test_df     =   pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
            
        else:
            #   Fallback para divisão aleatória estratificada por utilizador
            log_and_print(path_log, "Poucos dados temporais -> usando divisão aleatória estratificada", "info")
            return self.random_split(df_sorted)
        
        #   Verificar sobreposição
        train_users =   set(train_df['user'].unique()) if len(train_df) > 0 else set()
        val_users   =   set(val_df['user'].unique()) if len(val_df) > 0 else set()
        test_users  =   set(test_df['user'].unique()) if len(test_df) > 0 else set()
        
        overlap_val     =   len(train_users.intersection(val_users))
        overlap_test    =   len(train_users.intersection(test_users))
        
        message =   (
            f"Sobreposição de utilizadores:\n"
            f"  Treino-Validação: {overlap_val}/{len(val_users)} ({overlap_val/max(len(val_users),1)*100:.1f}%)\n"
            f"  Treino-Teste: {overlap_test}/{len(test_users)} ({overlap_test/max(len(test_users),1)*100:.1f}%)"
        )
        log_and_print(path_log, message, "info")
        
        #   Se sobreposição muito baixa, forçar correção
        if overlap_test < len(test_users) * 0.5:    #   Menos de 50% sobreposição
            log_and_print(path_log, "Sobreposição insuficiente - corrigindo...", "normal")
            test_df, train_df   =   self.force_user_overlap(test_df, train_df, min_overlap=0.7)
        
        message =   (
            f"Divisão temporal final corrigida:\n"
            f"Treino: {len(train_df)} interações\n"
            f"Validação: {len(val_df)} interações\n"
            f"Teste: {len(test_df)} interações"
        )
        log_and_print(path_log, message, "info")
        
        return train_df, val_df, test_df
    
    """
        Divisão aleatória melhorada mantendo cobertura de utilizadores
    """
    def random_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "Aplicando divisão aleatória...","normal")
        
        test_size           =   self.cfg.test_size
        random_state        =   self.cfg.random_state
        validation_split    =   self.cfg.validation_split

        #   Garantir que todos os utilizadores aparecem em todos os conjuntos
        users   =   df['user'].unique()
        train_dfs, val_dfs, test_dfs    =   [], [], []
        
        for user in users:
            user_data   =   df[df['user'] == user]
            
            if len(user_data) >= 3:  #  Mínimo para dividir em 3 conjuntos
                #   Dividir em treino + (validação e teste)
                user_train, user_temp   =   train_test_split(
                    user_data, 
                    test_size=test_size + validation_split, 
                    random_state=random_state
                )
                
                #   Dividir validação e teste
                if len(user_temp) >= 2:
                    val_size    =   validation_split / (test_size + validation_split)
                    user_val, user_test =   train_test_split(
                        user_temp,
                        test_size=1-val_size,
                        random_state=random_state
                    )
                else:
                    #   Muito poucos dados -> colocar no teste
                    user_val    =   pd.DataFrame()
                    user_test   =   user_temp
                
                train_dfs.append(user_train)
                if len(user_val) > 0:
                    val_dfs.append(user_val)
                test_dfs.append(user_test)
                
            elif len(user_data) == 2:
                #   Colocar 1 no treino, 1 no teste
                user_train  =   user_data.iloc[:1]
                user_test   =   user_data.iloc[1:]
                train_dfs.append(user_train)
                test_dfs.append(user_test)
                
            else:
                #   Apenas 1 interação -> colocar no treino
                train_dfs.append(user_data)
        
        train_df    =   pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
        val_df      =   pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()
        test_df     =   pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
        
        message =   (
            f"Divisão aleatória\n:"
            f"Treino: {len(train_df)} interações, {train_df['user'].nunique()} utilizadores\n"
            f"Validação: {len(val_df)} interações, {val_df['user'].nunique()} utilizadores\n"
            f"Teste: {len(test_df)} interações, {test_df['user'].nunique()} utilizadores"
        )
        log_and_print(path_log, message, "info")
        
        return train_df, val_df, test_df
    
    """
        Força sobreposição mínima entre utilizadores de teste e treino
    """
    def force_user_overlap(self, test_df: pd.DataFrame, train_df: pd.DataFrame, min_overlap: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log

        test_users  =   set(test_df['user'].unique())
        train_users =   set(train_df['user'].unique())
        
        missing_users   =   test_users - train_users
        target_missing  =   max(0, len(missing_users) - int(len(test_users) * (1 - min_overlap)))
        
        message =   (
            f"Forçando sobreposição: {len(missing_users)} utilizadores órfãos, "
            f"movendo {target_missing} para treino"
        )
        log_and_print(path_log, message, "normal")
        
        if target_missing > 0:
            #   Selecionar utilizadores a mover para treino
            users_to_move   =   list(missing_users)[:target_missing]
            
            #   Mover algumas interações destes utilizadores para treino
            move_to_train   =   []
            remaining_test  =   []
            
            for _, row in test_df.iterrows():
                if row['user'] in users_to_move:
                    #   Mover 50% das interações deste utilizador para treino
                    if np.random.random() < 0.5:
                        move_to_train.append(row)
                    else:
                        remaining_test.append(row)
                else:
                    remaining_test.append(row)
            
            if move_to_train:
                train_addition  =   pd.DataFrame(move_to_train)
                train_df        =   pd.concat([train_df, train_addition], ignore_index=True)
                
            test_df =   pd.DataFrame(remaining_test) if remaining_test else pd.DataFrame()
        
        return test_df, train_df

    """
        Guarda os conjuntos de treino, validação e teste
    """
    def save_splits(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        path_log    =   self.cfg.path_log

        #   Criar diretorias se necessário
        train_dir   =   os.path.dirname(self.cfg.path_06_collaborative_train_csv_file)
        os.makedirs(train_dir, exist_ok=True)
        
        #   Guardar Treino e Teste
        train_df.to_csv(self.cfg.path_06_collaborative_train_csv_file, index=False)
        test_df.to_csv(self.cfg.path_06_collaborative_test_csv_file, index=False)
        
        #   Guardar validação se existir
        if len(val_df) > 0:
            val_path    =   self.cfg.path_06_collaborative_train_csv_file.replace('train.csv', 'validation.csv')
            val_df.to_csv(val_path, index=False)
            log_and_print(path_log, f"Conjunto de validação guardado em {val_path}","success")

        message =   (
            f"Divisões guardadas:\n"
            f"  Treino: {self.cfg.path_06_collaborative_train_csv_file}\n"
            f"  Teste: {self.cfg.path_06_collaborative_test_csv_file}"
        )
    
    """
        Divisão temporal para dados de um único ano
    """
    def temporal_split_single_year(self, df: pd.DataFrame, test_size: float, validation_split: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        #   Ordenar por data (aproximada pelo índice dentro do ano) e utilizador
        df_sorted   =   df.sort_values(['user', 'item']).reset_index(drop=True)
        
        #   Calcular pontos de corte
        total_size          =   len(df_sorted)
        test_split_point    =   int(total_size * (1 - test_size))
        val_split_point     =   int(test_split_point * (1 - validation_split))
        
        train_df    =   df_sorted.iloc[:val_split_point].copy()
        val_df      =   df_sorted.iloc[val_split_point:test_split_point].copy()
        test_df     =   df_sorted.iloc[test_split_point:].copy()
        
        return train_df, val_df, test_df
    
    """
        Garante que utilizadores nos conjuntos de teste/validação também aparecem no treino
    """
    def ensure_user_coverage(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        path_log    =   self.cfg.path_log
        train_users =   set(train_df['user'].unique())
        
        #   Processar conjunto de validação
        val_orphaned    =   val_df[~val_df['user'].isin(train_users)]
        val_df          =   val_df[val_df['user'].isin(train_users)]
        
        #   Processar conjunto de teste
        test_orphaned   =   test_df[~test_df['user'].isin(train_users)]
        test_df         =   test_df[test_df['user'].isin(train_users)]
        
        #   Redistributir utilizadores órfãos
        if len(val_orphaned) > 0:
            message =   f"Movendo {len(val_orphaned)} interações órfãs da validação para o teste"
            log_and_print(path_log, message, "normal")
            test_df =   pd.concat([test_df, val_orphaned], ignore_index=True)
        
        if len(test_orphaned) > 0:
            message =   f"Removendo {len(test_orphaned)} interações órfãs do teste"
            log_and_print(path_log, message, "normal")
        
        return val_df, test_df

def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    splitter    =   DataSplitter(cfg)

    #   Carregar dados processados
    processed_path  =   cfg.path_06_collaborative_processed_data_csv_file
    if not os.path.exists(processed_path):
        message =   "Dados processados não encontrados. A executar processamento..."
        log_and_print(path_log, message, "info")

        processor   =   DataProcessor(cfg)
        df          =   processor.load_data()
        df, _, _    =   processor.preprocess_data(df)
    else:
        df  =   pd.read_csv(processed_path)
        log_and_print(path_log, f"Dados carregados: {df.shape}", "success")
        
    #   Fazer a divisão conforme configuração
    split_method    =   cfg.split_method
    log_and_print(path_log, f"Usando método de divisão: {split_method}", "normal")
        
    if split_method == 'temporal':
        train_df, val_df, test_df   =   splitter.temporal_split(df)
    else:
        train_df, val_df, test_df   =   splitter.random_split(df)

    #   Guardar as divisões
    splitter.save_splits(train_df, val_df, test_df)

    #   Estatísticas finais
    statistics1  =   (
        f"\nEstatísticas finais:\n"
        f"Treino: {train_df.shape} -> Utilizadores: {train_df['user'].nunique()}, Itens: {train_df['item'].nunique()}\n"
    )
    log_and_print(path_log, statistics1, "info")
    if len(val_df) > 0:
        statistics2  =   f"Validação: {val_df.shape} -> Utilizadores: {val_df['user'].nunique()}, Itens: {val_df['item'].nunique()}"
        log_and_print(path_log, statistics2, "info")
    statistics3 =   f"Teste: {test_df.shape} - Utilizadores: {test_df['user'].nunique()}, Itens: {test_df['item'].nunique()}"
    log_and_print(path_log, statistics3, "info")

    #   Verificar sobreposição de utilizadores
    train_users =   set(train_df['user'].unique())
    test_users  =   set(test_df['user'].unique())
    overlap     =   len(train_users.intersection(test_users))
    message     =   f"Utilizadores em comum entre treino e teste: {overlap}/{len(test_users)} ({overlap/len(test_users)*100:.1f}%)"
    log_and_print(path_log, message, "info")

    


if __name__ == "__main__":
    main()