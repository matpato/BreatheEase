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

# from tracemalloc import stop
# import ssmpy
# import datatable as dt
# import sqlite3
# from scipy import stats
# import sys
# if os.path.isdir( "DiShIn" ):
#     pass
# sys.path.insert( 1, '/KB/src/DiShIn/sspmy/' )
# import pkg_resources
# pkg_resources.require("pyparsing==2.4.7")
# import pyparsing
# from rdflib import Graph, Literal, Namespace, URIRef
# from rdflib.namespace import RDF, RDFS
# import merge_files

import os
import pandas as pd
import time
from datetime import datetime
import numpy as np

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u4_kb.utils_4_0_ontologies import update_onto, load_items, verify_ontology_load, get_entities_labels, get_db_path
from utils.u4_kb.utils_4_1_database import check_database, wait_for_mysql, get_similar, backup_database, create_table, save_to_mysql
from utils.u4_kb.utils_4_2_dataset import upload_dataset, id2index, save_to_csv, save_metadata
from utils.u0_system.utils_0_1_prints import log_and_print, log_only, log_close

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

SUBSET_NUMBER_FILES =   6

def main():
    start   =   datetime.now()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.KB)

     #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_kb, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_kb_3_create, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 04 KB - Base de Conhecimento", "title")
    
    #   Define o mais comum em percentagem, por defeito é 'primeiro quartil'
    quartile    =   cfg.n
    normalized  =   cfg.normalized

    path2ds =   cfg.path_04_kb_dataset_csv_file
    
    if os.path.exists(path2ds):
        # Caso de único arquivo grande
        lst_path2ds =   [path2ds]
    else:
        #   Caso o conjunto de dados esteja distribuído por vários ficheiros
        lst_path2ds =   path2ds.split('.csv')[0]
        lst_path2ds =   [f"{lst_path2ds}_{i}_.csv" for i in range(1, (SUBSET_NUMBER_FILES+1))]

    active_lexicons =   cfg.active_lexicons

    #   updating ontologias  
    update_onto(cfg, active_lexicons)

    #   Esperar MySQL ficar pronto
    if not wait_for_mysql(cfg):
        return

    #   Conectar à tabela mysql e creá-la se não existir
    check_database(cfg)

    count   =   0
    for onto in active_lexicons:
        _graph, success =   load_items(cfg, onto)

        if not success:
            message_error   =   f"Falha ao carregar ontologia {onto}. Pulando para a próxima..."
            log_and_print(path_log, message_error, "error")
            continue

        #   Verificação detalhada
        is_valid, message   =   verify_ontology_load(_graph, onto)

        if not is_valid:
            message_error   =   f"Problema na ontologia {onto}: {message}"
            log_and_print(path_log, message_error, "error")
            continue

        #   dataset contem <user, item, rating>
        message_success =   f"Ontologia {onto} carregada com sucesso! Triplos: {len(_graph)}"
        log_and_print(path_log, message_success, "success")
        
        fcount  =   0
        for path2ds in lst_path2ds:
            fcount+=1
            df_ds   =   upload_dataset(path2ds, onto.upper()+'_' )

            # cols_name   =   ["comp_1", "comp_2", "sim_resnik", "sim_lin", "sim_jc", "sim_rel",\
            #                    "sim_jac", "sim_islch"]

            cols_name   =   ["comp_1", "comp_2", "sim_resnik", "sim_lin", "sim_jc"]
            if cfg.use_dishin:
                cols_name.extend(["sim_rel", "sim_jac", "sim_islch"])

            if onto.startswith('chebi'):
                cols_name.extend(["sim_tanimoto", "sim_morgan"])

            for s in cols_name[2:]:
                count += 1
                log_and_print(path_log, f'sim: {s}', "info")

                sim_table   =   'similarity_structural' if s.startswith('sim_tanimoto') or s.startswith('sim_morgan') else cfg.tablename    
                # ssmpy.semantic_base(get_db_path(cfg, onto))

                if normalized:
                    sim_table='_'.join(['norm',sim_table,onto,s])
                    # df_similar = get_similar(cfg, sim=s) # sim_table, quartile, sim=s, norm='min-max')    
                    df_similar  =   get_similar(
                        cfg,
                        sim_table,
                        quartile,
                        sim=s, 
                        norm='min-max')
                else:
                    df_similar  =   get_similar(
                        cfg, 
                        '_'.join([sim_table,onto]),
                        quartile,
                        sim=s
                    )
                
                if df_similar.empty:
                    log_and_print(path_log, f"DataFrame vazio para {s}. Pulando...", "error")
                    continue

                df_similar.comp_1   =   onto.upper()+'_'+df_similar.comp_1.map(str)
                df_similar.comp_2   =   onto.upper()+'_'+df_similar.comp_2.map(str)
                # print(df_similar[['comp_1', 'comp_2']].head(5))
                message =   df_similar[['comp_1', 'comp_2']].head(5).to_string()
                log_and_print(path_log, message, "info")

                #   Encontrar índice onde item1 existe no dataframe
                df_pair =   pd.DataFrame()

                for item1 in df_ds[['item']].drop_duplicates().values.tolist():
                    idx =   df_ds.index[df_ds['item']==''.join(item1)].tolist()
                    #   get item2 list 
                    item2   =   df_similar[df_similar['comp_1']==''.join(item1)]['comp_2']
                    #   Se a entidade não tiver um antepassado, continue
                    if item2.empty:
                        continue
                
                    pair    =   pd.DataFrame([{'user':df_ds.at[i,'user'],'user_name':df_ds.at[i,'user_name'],'item':c,\
                        'rating':df_ds.at[i,'rating'],'year':df_ds.at[i,'year']} for i in idx for c in item2 ])
                    
                    df_pair =   pd.concat([df_pair, pair],ignore_index=True)
                
                #   Anexar valores do dataframe original e ordenar por utilizador
                df_ds   =   pd.concat([df_ds, df_pair],ignore_index=True)
                # print(f'ds1: {df_ds.head(10)}')
                log_and_print(path_log, f"ds1: {df_ds.head(10)}", "info")

                df_ds.sort_values(by=['user'], inplace=True, ascending=True, ignore_index=True)
                df_ds.reset_index(drop=True, inplace=True)

                sum_df  =   df_ds.groupby(['user', 'user_name', 'item', 'year']).size().reset_index().rename(columns={0: 'rating'})
                #   Repor todos os valores para 1
                sum_df['rating']=1
                df_id, _    =   id2index(sum_df, 'user')
                # print(f"df_id: {df_id.head(5)}")
                log_only(path_log, f"df_id: {df_id.head(5)}", "info")
            
                # ## ---------- get entities names ----------
                list_of_entities    =   df_id.item.unique()
                log_and_print(path_log, f"Entidades encontradas: {list_of_entities}", "info")
                entities_label  =   get_entities_labels(path_log, _graph, list_of_entities)

                df_entities                 =   pd.DataFrame(list_of_entities, columns=["item_id"])
                df_entities["entity_name"]  =   np.array(entities_label)

                log_and_print(path_log, "Rótulos Mapeados", "info")
                df_id["item_name"]  =   df_id["item"].map(df_entities.set_index('item_id')["entity_name"]).fillna(0)
                log_and_print(path_log, f"df_id: {df_id.head(5)}", "info")
                
                log_and_print(path_log, "Guardando dados...", "normal")
                # path='_'.join([cfg.path2kb.split('.')[0],onto,s,'.csv'])
                path    =   '_'.join([cfg.path_04_kb_similarity_csv_file.split('.')[0],str(fcount),onto,s,'.csv'])
                if 'year' in df_id.columns:
                    save_to_csv(path_log=path_log, df=df_id[['user','user_name', 'item', 'item_name', 'rating', 'year']], \
                        path=path) 
                else:
                    save_to_csv(path_log=path_log, df=df_id[['user', 'user_name', 'item', 'item_name', 'rating']], \
                        path=path)
    
    backup_database(cfg)

    #   Guardar meta-informação: data, hora, base de dados, conjunto de dados e etiqueta da ontologia no ficheiro txt
    metadata    =   f'Run: python3 action_3_create_kbds.py \n \
                Create KB dataset \n \
                Date: {datetime.now()} \n \
                Duration: {datetime.now() - start} \n\
                Ontologies: {active_lexicons}\n\
                Results: { cfg.path_04_kb_similarity_csv_file, path2ds }\n\
                '
    save_metadata(cfg.path_04_kb_info, metadata)
    log_close(path_log, metadata)

if __name__ == '__main__':
    main()