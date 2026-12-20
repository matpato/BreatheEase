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
from datetime import datetime
import time
import pandas as pd

import ssmpy
import os
import inspect

try:
    from DiShIn.ssmpy import light_similarity as dishin_light_similarity
except ImportError:
    dishin_light_similarity = None

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print, log_only, log_close

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase, PhaseConfig

from utils.u4_kb.utils_4_0_ontologies import (
    update_onto, load_items, verify_ontology_load, get_db_path
)
from utils.u4_kb.utils_4_1_database import (
    wait_for_mysql, check_database, create_table, save_to_mysql
)
from utils.u4_kb.utils_4_2_dataset import upload_dataset, save_metadata

from utils.u4_kb.utils_4_3_ancestor import GetAncestors



# ************************************************************************************* #
# ************************************   DISPLAY   ************************************ #
# ************************************************************************************* #
pd.set_option('display.max_columns', None)
# pd.set_option("max_rows", None)
pd.options.display.max_rows = 999


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #

#   Verifica quais métodos estão disponíveis no ssmpy
def check_ssmpy_methods(path_log):
    # print("Métodos disponíveis no ssmpy:")
    log_and_print(path_log, "Métodos disponíveis no ssmpy:", "info")
    
    for name, obj in inspect.getmembers(ssmpy):
        if inspect.isfunction(obj):
            # print(f"- {name}()")
            log_and_print(path_log, f"- {name}()", "normal")
    
    # print("\nAtributos disponíveis no ssmpy:")
    log_and_print(path_log, "Atributos disponíveis no ssmpy:", "normal")
    
    for name in dir(ssmpy):
        if not name.startswith('__'):
            # print(f"- {name}")
            log_and_print(path_log, f"- {name}", "normal")


def save_csv_temp(sim_df, output_file):
    if not os.path.exists(output_file):
        sim_df.to_csv(output_file, index=False)
    else:
        sim_df.to_csv(output_file, mode='a', header=False, index=False)


# ************************************************************************************* #
# *************************************   MAIN    ************************************* #
# ************************************************************************************* #
def main():
    start   =   datetime.now()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.KB)

     #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_kb, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_kb_1_calculate, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 04 KB - Base de Conhecimento", "title")
    
    path_dataset    =   cfg.path_04_kb_dataset_csv_file
    active_lexicons =   cfg.active_lexicons

    #   Verificando ssmpy
    # check_ssmpy_methods(path_log)

    #   update de ontologias
    update_onto(cfg, active_lexicons)

    #   Esperar MySQL ficar pronto
    if not wait_for_mysql(cfg):
        return
    
    #   Ligar à tabela mysql e criar se não existir
    check_database(cfg)

    table_name  =   cfg.tablename

    # Definir colunas
    if cfg.use_dishin:    
        cols_name   =   ["comp_1", "comp_2", "sim_resnik", "sim_lin", "sim_jc", \
                            "sim_rel", "sim_jac", "sim_islch"]
    else:
        cols_name   =   ["comp_1", "comp_2", "sim_resnik", "sim_lin", "sim_jc"]
        
    df          =   pd.DataFrame(columns=cols_name)

    count, count_item, count_onto   =   0, 0, 0

    for onto in active_lexicons:
        _graph, success = load_items(cfg, onto)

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
        
        message =   f"Ontologia {onto} carregada com sucesso! Triplos: {len(_graph)}"
        log_and_print(path_log, message, "success")

        ssmpy.semantic_base(get_db_path(cfg, onto))

        #   Criar tabela no MySQL
        # create_table(arg, '_'.join([table_name,onto]))
        if not create_table(cfg, '_'.join([table_name,onto])):
            message_error   =   f"Falha ao criar tabela para {onto}. Pulando processamento..."
            log_and_print(path_log, message_error, "error")
            continue

        #   dataset contem <user, item, rating>
        df_dataset  =   upload_dataset(path_dataset, onto.upper()+'_' )
        # log_and_print(path_log, f"{df_dataset}", "info")
        log_only(path_log, f"{df_dataset}", "info")

        list_of_entities = df_dataset.item.unique()
        # log_and_print(path_log, f"{list_of_entities}", "info")
        log_only(path_log, f"{list_of_entities}", "info")

        count_onto+=1
        #   Inicializar ancestor - Verificar criação do objeto
        try:
            ancestor = GetAncestors("http://purl.obolibrary.org/obo/")
            message_success =   f"GetAncestors inicializado para ontologia {onto}"
            log_and_print(path_log, message_success, "success")
        except Exception as e:
            message_error   =   f"Falha ao criar GetAncestors: {str(e)}"
            log_and_print(path_log, message_error, "error")
            continue

        for item in list_of_entities:            
            count+=1
            count_item+=1

            message =   f"{count_item}:  {item}"
            log_and_print(path_log, message, "info")

            #   Inicializar ancestor - Verificar criação do objeto
            # try:
            #     ancestor = GetAncestors("http://purl.obolibrary.org/obo/")
            #     message_success =   f"Objeto GetAncestors criado para {item}"
            #     log_and_print(path_log, message_success, "success")
            # except Exception as e:
            #     message_error   =   f"Falha ao criar GetAncestors: {str(e)}"
            #     log_and_print(path_log, message_error, "error")
            #     continue

            #   Obter ID primário (apenas para ChEBI)
            original_item   =   item
            if item.startswith('CHEBI') or item.startswith('chebi'):
                try:
                    id  =   ancestor.get_primary_id(_graph, item)
                    if id is not None:
                        item        =   id.split('/')[-1]
                        message_2   =   f"Entidade obsoleta {original_item} -> ID actual: {item}"
                        log_and_print(path_log, message_2, "success")
                    else:
                        message_2   =   f"Entidade {original_item} nao e obsoleta, mantendo ID original"
                        log_and_print(path_log, message_2, "info")
                except Exception as e:
                    message_2   =   f"Erro ao obter ID primário: {str(e)}"
                    log_and_print(path_log, message_2, "error")
                    #   Reverte para o ID original
                    item = original_item
            
            #   Obter ancestrais e criar lista com os seus id
            try:
                parents =   ancestor.get_ancestors(_graph, item)
                #   Verificar se retornou resultados
                if not parents:
                    message_2   =   f"Nenhum ancestral encontrado para {item}"
                    log_and_print(path_log, message_2, "info")
                    ancestor_ids    =   []

                else:
                    ancestor_ids = [s.split('/')[-1] for s in parents if s is not None]
                    message_2   =   f"{len(ancestor_ids)} ancestrais encontrados para {item}"
                    log_and_print(path_log, message_2, "success")
            
            except Exception as e:
                message_2   =   f"Erro ao obter ancestrais: {str(e)}"
                log_and_print(path_log, message_2, "error")

                ancestor_ids    =   []

            #   Processamento adicional para ChEBI
            if (item.startswith('CHEBI') or item.startswith('chebi')) and cfg.second_search:
                new_ancestor_ids    =   []
                for a in ancestor_ids:
                    try:
                        id  =   ancestor.get_primary_id(_graph, a)
                        if id is not None:
                            new_id  =   id.split('/')[-1]
                            if new_id not in ancestor_ids and new_id not in new_ancestor_ids:
                                new_ancestor_ids.append(new_id)
                                log_and_print(path_log, f"Ancestral obsoleto {a} -> {new_id}", "success")
                        # None e normal para entidades nao-obsoletas, nao registar como erro
                    except Exception as e:
                        log_and_print(path_log, f"Erro ao processar ancestral {a}: {str(e)}", "error")
                ancestor_ids.extend(new_ancestor_ids)
                ancestor_ids = list(dict.fromkeys(ancestor_ids))  # deduplicar mantendo ordem
            
            #   Remover duplicados após extensão
            #ancestor_ids = list(set(ancestor_ids))
            #ancestor_ids = list(set(ancestor_ids + new_ancestor_ids))
            ancestor_ids = list(dict.fromkeys(ancestor_ids))
            message =   f"Total de ancestrais únicos: {len(ancestor_ids)}"
            log_and_print(path_log, message, "info")

            #   Juntar todas as entidades com os seus antepassados e depois selecionar apenas os 15% com maior semelhança semântica
            conn    =   ssmpy.create_connection(get_db_path(cfg, onto))

            ## SSMPY — resnik, lin, jc (e rel, jac se disponivel)
            results_ssmpy   =   ssmpy.light_similarity(conn, [item], ancestor_ids, 'all', 20)
            results1        =   [r for result in results_ssmpy for r in result]

            if cfg.use_dishin and dishin_light_similarity is not None:
                ## DiShIn — rel, jac, islch
                results_dishin  =   dishin_light_similarity(conn, [item], ancestor_ids, 'all', 20)
                results2        =   [r for result in results_dishin for r in result]

                log_only(path_log, f"Calculo semântico para item: {item}", "info")
                log_only(path_log, f"ssmpy: {len(results1)} resultados, DiShIn: {len(results2)} resultados", "info")

                # Criar DataFrames e fazer merge
                sim_df1 =   pd.DataFrame(results1, columns=cols_name[:5])
                sim_df2 =   pd.DataFrame(results2, columns=cols_name[:2] + cols_name[5:8])
                sim_df  =   sim_df1.merge(sim_df2, on=['comp_1', 'comp_2'])

            else:
                log_only(path_log, f"Calculo semântico para item: {item}", "info")
                log_only(path_log, f"ssmpy: {len(results1)} resultados", "info")
                # Criar DataFrame apenas com colunas do SSMPY
                sim_df  =   pd.DataFrame(results1, columns=cols_name)


            #   Salvar resultados completos para análise
            dir_temp    =   cfg.dir_04_kb_dataset_temp
            os.makedirs(dir_temp, exist_ok=True)

            # if cfg.use_dishin:
            #     file_name   =   f"{onto}_sim_compare_temp_1_sim_df1.csv"
            #     file_path   =   os.path.join(dir_temp, file_name)
            #     save_csv_temp(sim_df1, file_path)
            #     file_name   =   f"{onto}_sim_compare_temp_2_sim_df2.csv"
            #     file_path   =   os.path.join(dir_temp, file_name)
            #     save_csv_temp(sim_df2, file_path)
            # file_name   =   f"{onto}_sim_compare_temp_3_sim_df_merge.csv"
            # file_path   =   os.path.join(dir_temp, file_name)
            # save_csv_temp(sim_df, file_path)
            
            #   Remover linhas em que as entidades são iguais (evitar sim = 1)
            sim_df = sim_df[sim_df['comp_1'] != sim_df['comp_2']]
            sim_df = sim_df.loc[~(sim_df[cols_name[2:]]==0).all(axis=1),:]
            
            # file_name   =   f"{onto}_sim_compare_temp_4_sim_df_remove.csv"
            # file_path   =   os.path.join(dir_temp, file_name)
            # save_csv_temp(sim_df, file_path)

            # file_name   =   f"{onto}_sim_compare_temp_5_df.csv"
            # file_path   =   os.path.join(dir_temp, file_name)
            # save_csv_temp(sim_df, file_path)

            df  =   pd.concat([df, sim_df],ignore_index=True)
            # file_name   =   f"{onto}_sim_compare_temp_6_df_concat.csv"
            # file_path   =   os.path.join(dir_temp, file_name)
            # save_csv_temp(sim_df, file_path)

            #check if the table end
            ##  ---------- SAVE ALL IN DB FOR EACH 500 ROWS ---------- ##
            if count>499:
                #   Criação de engine para base de dados MYSQL para inserção de pandas DataFrame na base de dados
                save_to_mysql(cfg, df.drop_duplicates(['comp_1','comp_2'], keep='first'), '_'.join([table_name,onto]), onto.upper()+'_' )
                # reset all values
                print("***** SAVE IN MYSQL ********")
                df = pd.DataFrame(columns=cols_name)
                sim_df = pd.DataFrame()
                count = 0
                # close connection
                conn.close()
                time.sleep(.5)

            #  ---------- END OF SAVE ALL IN DB FOR EACH 500 ROWS ---------- ##

        ##  ---------- SAVE ALL REMAINING VALUES IN DB---------- ##     
        if not df.empty:
            #   Criação de engine para base de dados MYSQL para inserção de pandas DataFrame na base de dados
            save_to_mysql(cfg, df.drop_duplicates(['comp_1','comp_2'], keep='first'), '_'.join([table_name,onto]), onto.upper()+'_' ) 
            #   Repor todos os valores
            df      =   pd.DataFrame(columns=cols_name)
            sim_df  =   pd.DataFrame()
            count   =   0
            # Fecha conecção
            conn.close()                      
        ##  ---------- END OF SAVE ALL REMAINING VALUES IN DB---------- ##

    #   Guardar meta-informação: data, hora, base de dados, conjunto de dados e etiqueta da ontologia no ficheiro txt
    metadata = f'Run: python3 calculate_similarity_cord19.py \n \
                Date: {datetime.now()} \n  \
                Duration: {datetime.now() - start} \n\
                Ontologies: {active_lexicons}\t No. entities: {count_item}\n\
                Use_DiShIn: {cfg.use_dishin}\t Second_Search: {cfg.second_search}\n\
                Results: { cfg.path_04_kb_similarity_csv_file, path_dataset }\n\
                '
    save_metadata(cfg.path_04_kb_info, metadata)
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()