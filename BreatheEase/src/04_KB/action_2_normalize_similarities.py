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
import time
from datetime import datetime
import numpy as np
import os
from sklearn import preprocessing
import math
from scipy import stats

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u4_kb.utils_4_1_database import check_database, wait_for_mysql, get_column, create_norm_table, save_to_mysql
from utils.u4_kb.utils_4_2_dataset import save_metadata
from utils.u0_system.utils_0_1_prints import log_and_print, log_only, log_close

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


def database_norm(cfg, table, prefix, sim):
    table_full  =   '_'.join([table, prefix])
    
    message =   f"Acessando tabela: {table_full} para similaridade {sim}"
    log_and_print(cfg.path_log, message, "normal")

    result  =   get_column(cfg, table_full, column=sim)

    #   Verificar se a tabela existe e tem dados
    if result is None:
        message =   f"Tabela {table_full} não encontrada"
        log_and_print(cfg.path_log, message, "error")
        return pd.DataFrame(), None
    
    if len( result ) == 0:
        message =   f"Tabela {table_full} vazia"
        log_and_print(cfg.path_log, message, "error")
        return pd.DataFrame(), None
    
    if len( result ) != 0:
        table_norm  =   '_'.join(['norm', table, prefix, sim])
        create_norm_table(cfg, tablename=table_norm, prefix=prefix.upper()+'_', sim=sim)
        result  =   pd.DataFrame( np.array( result ), columns=['comp_1', 'comp_2', sim] )
        
        message = f"Primeiras linhas de {table_full}:\n{result.head(10)}"
        log_and_print(cfg.path_log, message, "info")
        
        return normalize(result, sim=sim), table_norm
    
def normalize(df,sim):
    tab         =   np.array(df[sim]).astype( 'float' )
    norm_arr1   =   preprocessing.normalize([tab], norm='l2')

    #   Z-score normalization or Standardization
    #   Eficiente apenas se os dados tiverem uma distribuição gaussiana. Sensível a outliers
    norm_zscore =   stats.zscore(tab)
    #   Min-Max Scaling
    scaler  =   preprocessing.MinMaxScaler()
    norm_arr2   =   scaler.fit_transform(pd.DataFrame(tab))

    #   Tanh Estimator
    #   Os estimadores de Tanh são considerados uma técnica de normalização mais eficiente e robusta.
    #   Não é sensível a outliers e também converge mais rapidamente do que a normalização do Z-score. 
    #   Produz valores entre -1 e 1 (Xi∈[−1,1]).
    norm_arr3   =   [0.5 * np.tanh(tab - np.mean(tab))/np.std(tab)*0.01]

    #   Sigmoid Normalization
    norm_arr4   =   [ 1/(1+math.exp(-i)) for i in tab]

    pair_norm   =   pd.DataFrame({'l2': norm_arr1[0], 'zscore': norm_zscore, 'min-max': norm_arr2[:,0],
        'tanh': norm_arr3[0], 'log-sig': norm_arr4})
    
    #   Fundir ambos os dataframes
    return df.merge(pair_norm,left_index=True, right_index=True).reset_index(drop=True)
    # return df.reset_index(drop=True).merge(pair_norm, left_index=True, right_index=True)

def main():
    start   =   datetime.now()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.KB)

     #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_kb, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_kb_2_normalize, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 04 KB - Base de Conhecimento", "title")
    
    active_lexicons =   cfg.active_lexicons

    #   Esperar MySQL ficar pronto
    if not wait_for_mysql(cfg):
        log_and_print(path_log, "Falha ao conectar ao MySQL", "error")
        return
    
    #   Ligar à tabela mysql e criar se não existir
    check_database(cfg)

    for onto in active_lexicons:
        message =   f"Processando ontologia: {onto}"
        log_and_print(path_log, message, "normal")
        
        # sim_name    =  ["sim_resnik", "sim_lin", "sim_jc", "sim_rel","sim_jac", "sim_islch"]
        sim_name    =  ["sim_resnik", "sim_lin", "sim_jc"]
        if cfg.use_dishin:
            sim_name.extend(["sim_rel", "sim_jac", "sim_islch"])

        if onto.startswith('chebi'):
            sim_name.extend(["sim_tanimoto", "sim_morgan"])

        count   =   0
        for s in sim_name: 
            count+=1

            table_name      =   lambda i: 'similarity_structural' if (i=="sim_tanimoto" or i=="sim_morgan") else cfg.tablename
            df, table_norm  =   database_norm(cfg, table=table_name(s), prefix=onto, sim=s)

            if not df.empty:
                prefix  =   onto.upper() + '_' if not onto.startswith('chebi') else ''
                save_to_mysql(cfg, df=df.drop_duplicates(), tablename=table_norm, prefix=onto.upper()+'_')
    
    log_and_print(path_log, 'Normalização terminada com SUCESSO!', "success")

    #   Guardar meta-informação: data, hora, base de dados, conjunto de dados e etiqueta da ontologia no ficheiro txt
    n_entities  =   df.shape[0] if 'df' in dir() and not df.empty else 0
    t_norm      =   table_norm if 'table_norm' in dir() else 'N/A'
    metadata    =   f'Run: python3 action_2_normalize_similarities.py \n \
                Date: {datetime.now()} \n \
                Duration: {datetime.now() - start} \n\
                Ontologies: {active_lexicons}\t No. entities: {n_entities}\n\
                Results: { t_norm }\n\
                '
    save_metadata(cfg.path_04_kb_info, metadata)
    log_close(path_log, metadata)
    








if __name__ == '__main__':
    main()