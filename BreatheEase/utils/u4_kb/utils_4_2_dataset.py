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

import os
from pathlib import Path

from scipy.sparse import coo_matrix

from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

'''
    Upload csv dataset which format is not "standard"
    :param csv_path: <user, item, rating, ... > csv file
    :param name_prefix: Prefix of the concepts to be extracted from the ontology
    :type name_prefix: string
    :return: datatable  <user, item, rating>
'''
def upload_dataset(csv_path, name_prefix):   
    matrix  =   pd.read_csv( csv_path, sep=',' )  
    if( len(matrix.columns) > 3 ):
        #   Substituir o nome da coluna se necessário
        matrix.columns  =   ['user', 'user_name', 'item', 'item_name', 'rating', 'year']
        # select < user, item, rating > from dataframe
        # matrix = matrix[['user', 'item', 'rating']]
    else:
        matrix.columns  =   ['user', 'item', 'rating']

    #if ( matrix.dtypes['item'] == np.object ):
    if ( matrix.dtypes['item'] == object ):
        #   Filtrar linhas para ontologia específica
        matrix  =   matrix[matrix['item'].str.startswith( name_prefix )]

    return matrix

def new_file(file):

    try:
        if not os.path.isfile(file):
            f   =   open(file, 'w')
    except OSError as error:
        print(error)  

'''
    This function will save all metadata about the process in txt file
    :param  filename: name of txt file
            line: all content
    :return none        
'''
def save_metadata(file, line):
    if not os.path.exists(os.path.dirname(file)):
        Path(os.path.dirname(file)).mkdir(parents=True, exist_ok=True) 

    new_file(file)    
    with open(file, 'r+') as f:
        content =   f.read()
        f.seek(0, 0)
        f.write(line.rstrip('\r\n') + '\n')
        f.write('------------------------------------------------------' + '\n' + content)
        f.close()

"""
    Mapeia os valores de uma coluna para os menores inteiros consecutivos possíveis.
    :param df: andas DataFrame contendo a coluna a ser processada user, item, rating
    :param column: nome da coluna para mapeamento
    :return: DataFrame com uma nova coluna index_{column} contendo os índices
"""
def id2index(df,column):
    #   Gera array de índices consecutivos
    # index_user = np.arange(0, len(df[column].unique()))
    new_index_arr   =   np.arange(0, len(df[column].unique()))

    #   Cria DataFrame de mapeamento
    # df_user_index = pd.DataFrame(df[column].unique(), columns=[column])
    # df_user_index["new_index"] = index_user
    df_index                =   pd.DataFrame(df[column].unique(), columns=[column])
    df_index["new_index"]   =   new_index_arr

    #   Nome dinâmico para a nova coluna
    new_column_name =   f"index_{column}"

    #   Mapeia os valores originais para os novos índices
    # df["index_user"] = df[column].map(df_user_index.set_index(column)["new_index"]).fillna(0)
    df[new_column_name] =   df[column].map(df_index.set_index(column)["new_index"]).fillna(0)
    
    # print(df)
    return df, df_index

"""
    Save data to csv file
    :param df: pandas Dataframe with columns <user, item, rating, ...>
    :param path: path to the csv file
    :return
"""
def save_to_csv(path_log, df, path, header = False, index = False, sep = ',', verbose = False):
    if verbose:
        # print("Saving df to path: {}".format(path))
        message1    =   f"Guardar df no caminho: {path}"
        log_and_print(path_log, message1, "info")
        # print("Columns in df are: {}".format(df.columns.tolist()))
        message2    =   f"As colunas em df são: {df.columns.tolist()}"
        log_and_print(path_log, message2, "info")

    if not os.path.exists(os.path.dirname(path)):
        Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)   
    
    df.to_csv(path, header = header, index = index, sep = sep)


def new_folder(path):
    try:
        if not os.path.exists(path):
            os.makedirs(path)
    except OSError as error:
        print(error)

"""
    :param matrix: pandas dataframe of user, item, rating
    :return: (item, user) rating sparse matrix
"""
def three_columns_matrix_to_csr(path_log, matrix):
    unique_item =   len(matrix.index_item.unique())
    unique_user =   len(matrix.index_user.unique())
    message     =   f"Unique items: {unique_item}, Unique users: {unique_user}"
    # print(message)
    log_and_print(path_log, message, "info")
    ratings_sparse = coo_matrix( (matrix.rating, (matrix.index_item, matrix.index_user)) )
    return ratings_sparse

"""
    Save data to csv file
    :param data: pandas Dataframe with columns <user, item, rating>
    :param path_csv: path to the csv file
"""
def save_final_data(data, path_csv):
    
    df  =   pd.DataFrame.from_dict( data )
    df  =   df.reindex( sorted( df.columns ), axis=1 )
    df.to_csv( path_csv )

"""
    Create directory to csv file
    :param path: path to save data
    :return
"""
def create_directory(path):
    return Path(path).mkdir(parents=True, exist_ok=True)