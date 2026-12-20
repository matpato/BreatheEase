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

# from itertools import product
# from pickle import TRUE
# import pymysql
# from sqlite3 import Error


import mysql.connector as connector
from mysql.connector import Error
import time

from sqlalchemy import create_engine
from sqlalchemy.sql import text

import numpy as np
import pandas as pd
import os
from datetime import datetime

from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

"""
Cria conexão com o MySQL
"""
def create_default_connection_mysql(cfg):
        
    #assert isinstance( arg.password,object )
    mydb = connector.connect(
        host=cfg.host,
        user=cfg.user,
        password=cfg.password,
        # Necessário para MySQL 8+
        auth_plugin='mysql_native_password',
        charset='utf8mb4',
        collation='utf8mb4_unicode_ci',
    )
    return mydb

"""
Create a connection to the mysql database specified by host, user, password and
    database name defined in config.ini
:param
:return 
    mydb: connection object
"""
def create_connection_mysql(cfg):
    mydb = create_default_connection_mysql(cfg)
    mydb.database = cfg.database
    return mydb

"""
    Create a pool and dialect together connection to provide a source of database and behavior
    :param
    :return engine: connection engine object
    """
def create_engine_mysql(cfg):
    # in case of connection error, change the host as in the next commented code
    host=cfg.host
    user=cfg.user
    passwd=cfg.password
    db_name=cfg.database

    return create_engine( "mysql+pymysql://{user}:{pw}@{host}/{db}"
                          .format( user=user,
                                   pw=passwd,
                                   host=host,
                                   db=db_name ),
                          pool_pre_ping=True )


"""
Espera o MySQL ficar disponível
"""
def wait_for_mysql(cfg, max_retries=30, delay=5):
    path_log    =   cfg.path_log
    
    retries =   0
    while retries < max_retries:
        try:
            
            # conn    =   mysql.connector.connect(
            conn    =   connector.connect(
                host=cfg.host,
                user=cfg.user,
                password=cfg.password,
                auth_plugin='mysql_native_password'
            )
            conn.close()
            # print("MySQL está disponível")
            log_and_print(path_log, "MySQL está disponível", "success")
            return True
        
        # except mysql.connector.Error as err:
        except connector.Error as err:
            message =   f"MySQL não está disponível ainda... ({retries+1}/{max_retries})"
            # print(message)
            log_and_print(path_log, message, "info")

            retries += 1
            time.sleep(delay)
    
    # print("Falha ao conectar ao MySQL após várias tentativas")
    log_and_print(path_log, "Falha ao conectar ao MySQL após várias tentativas", "error")
    return False

"""
Verifica e cria o banco de dados se necessário
"""
def check_database(cfg):
    path_log    =   cfg.path_log
    # global mydb
    mydb = None
    mycursor = None
    try:
        message =   f"Conectando ao MySQL: host={cfg.host}, user={cfg.user}"
        # print(message)
        log_and_print(path_log, message, "normal")

        mydb        =   create_default_connection_mysql(cfg)
        mycursor    =   mydb.cursor()
        db_name     =   cfg.database

        mycursor.execute("SHOW DATABASES")

        # check = False
        # for x in mycursor:
        #     #if x[0].decode( "unicode-escape" ) == db_name:  #scratchy
        #     # or,
        #     # if x[0].encode().decode( 'utf-8' ) == db_name: #chronos
        #     # or,
        #     # if x[0] == db_name:
        #     #     check = True
        #     # Correção para lidar com diferentes versões do conector
        #     db_name_str = x[0] if isinstance(x[0], str) else x[0].decode("utf-8")
            
        #     if db_name_str == db_name:
        #         check = True
        #         break
        # if not check:

        # databases = [
        #     db[0] for db in mycursor.fetchall()
        #     ]
        databases = [
            db[0] if isinstance(db[0], str) else db[0].decode("utf-8") 
            for db in mycursor.fetchall()
        ]
        
        if db_name not in databases:
            message =   f"Criando banco de dados: {db_name}"
            # print(message)
            log_and_print(path_log, message, "normal")

            mycursor.execute(f"CREATE DATABASE {db_name}")
            #mycursor.execute(f"USE {db_name}")
            #create_table(tablename)

            message =   f"Banco de dados '{db_name}' criado com sucesso"
            print(message)
            log_and_print(path_log, message, "success")

        else:
            message =   f"Banco de dados '{db_name}' já existe"
            # print(message)
            log_and_print(path_log, message, "info")

    except Error as e:
        message =   f"Erro ao conectar ao MySQL: {e}"
        print(message)
        log_and_print(path_log, message, "error")

    finally:
        # if mycursor:
        #     mycursor.close()
        #   Verifica se a conexão foi estabelecida antes de tentar fechar
        if mydb and mydb.is_connected(): 
            mycursor.close()
            mydb.close()
            
            # print("Conexão MySQL fechada")
            log_and_print(path_log, "Conexão MySQL fechada", "info")

"""
    :param df: pandas DataFrame
    :param engine: connection to engine object
    :param tablename: name of the table where the data are saved
    :param prefix: Prefix of the concepts to be extracted from the ontology
    :type prefix: string
"""
def save_to_mysql(cfg, df, tablename, prefix=None):
    # global mydb
    mydb        =   None
    mycursor    =   None

    # string_ontologies = {'CL', 'DOID', 'GO', 'HP', 'PATO', 'PR', 'RO', 'UBERON'}
    # int_ontologies = {'CHEBI','MPATH'}

    try:   
        engine  =   create_engine_mysql(cfg)
        con     =   engine.connect()

        if prefix is not None:
            if prefix.startswith('CHEBI') or prefix.startswith('MPATH'):
                # df.comp_1 = df.comp_1.map( lambda x: x.lstrip( prefix ) ).astype(int)
                # df.comp_2 = df.comp_2.map( lambda x: x.lstrip( prefix ) ).astype(int)
                df.comp_1   =   df.comp_1.map(lambda x: str(x).lstrip(prefix)).astype(float).astype(int)
                df.comp_2   =   df.comp_2.map(lambda x: str(x).lstrip(prefix)).astype(float).astype(int)

            else: # save to db with string type instead of int
                message = f"Conectando ao MySQL: host={cfg.host}, user={cfg.user}"
                # print(message)
                log_and_print(cfg.path_log, message, "normal")
                
                mydb    =   create_connection_mysql(cfg)

                # prepare a cursor object using cursor() method
                mycursor    =   mydb.cursor()

                # Prepare SQL query to alter column datatype.        
                sql = f"ALTER TABLE {tablename} \
                            MODIFY COLUMN `comp_1` VARCHAR(10), \
                            MODIFY COLUMN `comp_2` VARCHAR(10) \
                        "
                mycursor.execute( sql )
                
                df.comp_1   =   df.comp_1.map( lambda x: x.lstrip( prefix ) )
                df.comp_2   =   df.comp_2.map( lambda x: x.lstrip( prefix ) )
        
        df.to_sql(name=tablename, con=con, if_exists='append', index=False, method='multi', chunksize=10000)        
        # print('end save values')
        log_and_print(cfg.path_log, "Guardar valores", "normal")

    except Error as e:
        message =   "Erro ao conectar ao MySQL", e
        print(message)
        log_and_print(cfg.path_log, message, "error")
        
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
# VERSÃO 2
def save_to_mysql(cfg, df, tablename, prefix=None):
    mydb = None
    mycursor = None
    try:
        # Padronizar prefixo
        clean_prefix = prefix.strip('_') + '_' if prefix else ''
        
        # Definir tipo de dados baseado no prefixo
        dtype_map = {
            'comp_1': 'int' if clean_prefix.startswith(('CHEBI', 'MPATH')) else 'str',
            'comp_2': 'int' if clean_prefix.startswith(('CHEBI', 'MPATH')) else 'str'
        }
        
        # Remover prefixo e converter tipos
        for col in ['comp_1', 'comp_2']:
            if clean_prefix:
                df[col] = df[col].str.replace(clean_prefix, '')
            df[col] = df[col].astype(dtype_map[col])
        
        # Obter engine e salvar
        engine = create_engine_mysql(cfg)
        with engine.connect() as con:
            df.to_sql(
                name=tablename,
                con=con,
                if_exists='append',
                index=False,
                dtype=dtype_map,  # Especificar tipos no MySQL
                method='multi',
                chunksize=10000
            )
        print(f"Dados salvos em {tablename}")
        
    except Error as e:
        print(f"Erro MySQL: {e}")
    finally:
        if mydb and mydb.is_connected():
            mycursor.close() if mycursor else None
            mydb.close()
"""

"""
Cria tabela no MySQL e retorna status de sucesso
    Colunas:
        <id, comp_1, comp_2, sim_resnik, sim_lin, sim_jc, sim_rel, sim_jac, sim_islch, 
        sim_tanimoto, sim_morgan> 
    :param: none
    :return:
"""
def create_table(cfg, tablename):
    path_log    =   cfg.path_log
    # global mydb
    mydb        =   None
    mycursor    =   None
    try:
        message =   f"Criando tabela: {tablename}"
        print(message)
        log_and_print(path_log, message, "normal")

        mydb        =   create_connection_mysql(cfg)
        mycursor    =   mydb.cursor()

        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 0" )
        mycursor.execute( f"DROP TABLE IF EXISTS `{tablename}`" )

        if cfg.use_dishin: # Com DiShin
            create_query    =   (
                f" CREATE TABLE `{tablename}` ("
                "`id` INT NOT NULL AUTO_INCREMENT,"
                "`comp_1` INT NOT NULL,"  
                "`comp_2` INT NOT NULL, "
                "`sim_resnik` FLOAT NOT NULL, "
                "`sim_lin` FLOAT NOT NULL, "
                "`sim_jc` FLOAT NOT NULL, "
                "`sim_rel` FLOAT NOT NULL,"
                "`sim_jac` FLOAT NOT NULL,"
                "`sim_islch` FLOAT NOT NULL,"
                "`ts` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                " PRIMARY KEY (`id`), "
                "INDEX sim (`comp_1`,`comp_2`) ) ENGINE = InnoDB" 
            )
        else: # Sem DiShin
            create_query    =   (
                f" CREATE TABLE `{tablename}` ("
                "`id` INT NOT NULL AUTO_INCREMENT,"
                "`comp_1` INT NOT NULL,"  
                "`comp_2` INT NOT NULL, "
                "`sim_resnik` FLOAT NOT NULL, "
                "`sim_lin` FLOAT NOT NULL, "
                "`sim_jc` FLOAT NOT NULL, "
                "`ts` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,"
                " PRIMARY KEY (`id`), "
                "INDEX sim (`comp_1`,`comp_2`) ) ENGINE = InnoDB" 
            )

        mycursor.execute(create_query)
        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 1" )

        #   Verificar se a tabela foi criada
        mycursor.execute(f"SHOW TABLES LIKE '{tablename}'")
        result  =   mycursor.fetchone()

        if not result:
            message =   f"Tabela {tablename} não foi criada"
            log_and_print(path_log, message, "error")
            raise RuntimeError(message)
        
        message = f"Tabela {tablename} criada com sucesso"
        log_and_print(path_log, message, "success")
        return True
    
    except Error as e:
        message =   f"Erro ao criar tabela {tablename}: {e}"
        print(message)
        log_and_print(path_log, message, "error")
        return False
    
    except Exception as e:
        message =   f"Erro inesperado: {str(e)}"
        print(message)
        log_and_print(path_log, message, "error")
        return False
    
    finally:
        # if mydb.is_connected():
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()


"""   
    Create a table named norm_similarity with in mysql which columns are
        <id, comp_1, comp_2, similarity, l2, zscore, min-max, tanh, logistic sig> 
    :param: none
    :return:
"""
def create_norm_table(cfg, tablename,prefix,sim):
    if sim in ["sim_rel", 'sim_jac', 'sim_islch'] and not cfg.use_dishin:
        message = f"DiShIn desativado - não criando tabela para {sim}"
        log_and_print(cfg.path_log, message, "info")
        return

    # global mydb
    mydb        =   None
    mycursor    =   None
    try:
        #   Abrir a conexão com a base de dados
        mydb    =   create_connection_mysql(cfg)

        #   Prepara um objeto cursor usando o método cursor()
        mycursor    =   mydb.cursor()

        # Execute SQL query
        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 0" )
        mycursor.execute( f"DROP TABLE IF EXISTS `{tablename}`" ) 

        mycursor.execute(
            f" CREATE TABLE `{tablename}` (`id` INT NOT NULL AUTO_INCREMENT, \
            `comp_1` INT NOT NULL, \
            `comp_2` INT NOT NULL, \
            `{sim}` FLOAT NOT NULL, \
            `l2` FLOAT NOT NULL, \
            `zscore` FLOAT NOT NULL, \
            `min-max` FLOAT NOT NULL,\
            `tanh` FLOAT NOT NULL,\
            `log-sig` FLOAT NOT NULL,\
             PRIMARY KEY (`id`), \
             INDEX sim (`comp_1`,`comp_2`) ) ENGINE = InnoDB" )
        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 1" )
        
        if prefix.startswith('DOID'):
            # Prepare SQL query to alter column datatype.           
            sql = f"ALTER TABLE {tablename} \
                        MODIFY COLUMN `comp_1` VARCHAR(10), \
                        MODIFY COLUMN `comp_2` VARCHAR(10) \
                    "
            mycursor.execute( sql )

        message =   f"Tabela {tablename} existe"
        # print(message)
        log_and_print(cfg.path_log, message, "normal")

    except Error as e:
        message =   f"Erro ao conectar ao MySQL: {e}"
        # print(message)
        log_and_print(cfg.path_log, message, "error")

    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
    Save in a temp table all entities belongs to the 'first' quartile
    :param tablename: name of the table saved in mysql
    :param ntablename: name of the temp table saved in mysql
    :param quart: quartile
    :param sim: similarity metric
"""
def create_temp_table(cfg, tablename, ntablename, quart, sim, norm):
    # global mydb, result
    mydb        =   None
    result      =   None
    mycursor    =   None
    try:
        #   Abrir a conexão com a base de dados
        mydb    =   create_connection_mysql(cfg)

        #   Preparar um objeto cursor utilizando o método cursor()
        mycursor    =   mydb.cursor()

        # another option:
        # create table {ntablename} as 
        #     SELECT comp_1, comp_2 
        #     FROM (SELECT comp_1, comp_2, ntile(4) over (order by {sim} desc) sim 
        #           FROM {tablename}) as quartile 
        #     where quartile.sim = 4*.25;
        
        # sql = f" drop table if exists first_quartile_table;\
        #         SET @rowindex := -1;\
        #         CREATE TABLE first_quartile_table AS\
        #             SELECT AVG(t1.value)\
        #             FROM ( 	SELECT @rowindex:=@rowindex + 1 AS rowindex, {norm} as value\
        #                     FROM {tablename}\
        #                     ORDER BY {norm} desc ) AS t1,\
        #                 (	SELECT COUNT(*) AS count\
        #                     FROM {tablename} ) AS t2\
        #             WHERE t1.rowindex IN (FLOOR((t2.count-1)*{quart}) , FLOOR((t2.count)*{quart}));\
        #         drop table if exists {ntablename};\
        #         create table {ntablename} as\
        #             select comp_1, comp_2\
        #             from {tablename}\
        #             where {norm} > (select * from first_quartile_table)\
        #             order by {sim} desc;"
        # mycursor.execute( sql )

        #   Escapar nomes de colunas com caracteres especiais
        norm_escaped    =   f"`{norm}`" if norm else f"`{sim}`"
        sim_escaped     =   f"`{sim}`"
        
        #   Executar comandos individualmente
        commands    =   [
            "DROP TABLE IF EXISTS first_quartile_table",
            "SET @rowindex := -1",
            f"""
            CREATE TABLE first_quartile_table AS
                SELECT AVG(t1.value) AS avg_value
                FROM (
                    SELECT @rowindex:=@rowindex + 1 AS rowindex, 
                           {norm_escaped} AS value
                    FROM {tablename}
                    ORDER BY {norm_escaped} DESC 
                ) AS t1,
                (SELECT COUNT(*) AS count FROM {tablename}) AS t2
                WHERE t1.rowindex IN (FLOOR((t2.count-1)*{quart}), FLOOR((t2.count)*{quart}))
            """,
            f"DROP TABLE IF EXISTS `{ntablename}`",
            f"""
            CREATE TABLE `{ntablename}` AS
                SELECT comp_1, comp_2
                FROM {tablename}
                WHERE {norm_escaped} > (SELECT avg_value FROM first_quartile_table)
                ORDER BY {sim_escaped} DESC
            """
        ]

        for cmd in commands:
            mycursor.execute(cmd)
        mydb.commit()

        message =   "Tabela temporária já existente"
        print(message)
        log_and_print(cfg.path_log, message, "success")
        
        return True
        
    except Error as e:
        message =   f"Erro ao criar tabela temporária: {e}"
        # print(message)
        log_and_print(cfg.path_log, message, "error")
        return False
    
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
    Create a table named similarity with in mysql which columns are
        <id, comp_1, comp_2, sim_tanimoto, sim_morgan> 
    :param: none
    :return:
"""
def create_structuraltable(cfg, tablename):
    # global mydb
    mydb        =   None
    mycursor    =   None

    try:
        mydb        =   create_connection_mysql(cfg)
        mycursor    =   mydb.cursor()

        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 0" )
        mycursor.execute( f"DROP TABLE IF EXISTS `{tablename}`" )

        mycursor.execute(
            f" CREATE TABLE `{tablename}` (`id` INT NOT NULL AUTO_INCREMENT,"
            "`comp_1` INT NOT NULL,"  
            "`comp_2` INT NOT NULL, "
            "`sim_tanimoto` FLOAT NULL, "
            "`sim_morgan` FLOAT NULL, "
            " PRIMARY KEY (`id`), "
            "INDEX sim (`comp_1`,`comp_2`) ) ENGINE = InnoDB" )
        mycursor.execute( "SET FOREIGN_KEY_CHECKS = 1" )

        message =   f"Tabela {tablename} já existe"
        print(message)
        log_and_print(cfg.path_log, message, "success")
    
    except Error as e:
        message =   f"Erro ao conectar ao MySQL: {e}"
        print(message)
        log_and_print(cfg.path_log, message, "error")

    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
    Get the item 1, item 2, and column in the similarity db
    :param tablename: name of the table saved in mysql
    :param column: column
    :return result: pandas DataFrame
"""
def get_column(cfg, tablename, column='sim_resnik'):
    # global mydb, result
    mydb        =   None
    mycursor    =   None
    result      =   None
    try:
        # Open database connection
        mydb    =   create_connection_mysql(cfg)

        # prepare a cursor object using cursor() method
        mycursor    =   mydb.cursor()
        
        # Prepare SQL query to read a record into the database.        
        sql =   f"SELECT comp_1, comp_2, {column} FROM {tablename};"
        mycursor.execute( sql )

        result  =   mycursor.fetchall()
                
    except Error as e:
        message =   f"Erro ao conectar ao MySQL: {e}"
        print(message)
        log_and_print(cfg.path_log, message, "error")
        
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

    return result

"""
    Get the item 1, item 2 of the 1st quartile in the similarity db
    :param tablename: name of the table saved in mysql
    :param quart: quartile
    :param sim: similarity metric
    :return result: pandas DataFrame
"""
# def get_similar(cfg, sim): #tablename, quart, sim, norm
def get_similar(cfg, tablename, quart, sim, norm=None):
    ntablename  =   '_'.join(['first_quartile',sim])
    #   Criar uma tabela temporária para guardar todas as instâncias de entidades do primeiro quartil
    # create_temp_table(cfg, tablename, ntablename, quart, sim, norm)
    
    #   Criar tabela temporária e verificar sucesso
    if not create_temp_table(cfg, tablename, ntablename, quart, sim, norm):
        message =   f"Falha ao criar tabela temporária {ntablename}"
        # print(message)
        log_and_print(cfg.path_log, message, "error")

        #   Retorna DataFrame vazio
        return pd.DataFrame()  

    # global mydb, result
    mydb        =   None
    result      =   pd.DataFrame(columns=['comp_1', 'comp_2'])
    mycursor    =   None
    try:
        #   Abrir ligação com o banco de dados
        mydb    =   create_connection_mysql(cfg)

        #   Preparar um objeto cursor utilizando o método cursor()
        mycursor    =   mydb.cursor()
                
        # Prepare SQL query to read a record into the database.        
        # sql = f"SELECT comp_1, comp_2 FROM {tablename} where {sim} >= ( \
        #             SELECT {sim} \
        #             FROM ( SELECT s.*,  @row_num :=@row_num + 1 AS row_num \
        #                     FROM {tablename} s, (SELECT @row_num:=0) counter \
        #                     ORDER BY {sim} DESC ) temp \
        #             WHERE temp.row_num = ROUND({quart}* @row_num) \
        #         ) "
        sql =   f" select comp_1, comp_2\
                 from {ntablename};"
        mycursor.execute( sql )
       
        result  =   mycursor.fetchall()

        if result and len(result) != 0:
            result  =   pd.DataFrame(np.array(result), columns=['comp_1', 'comp_2'])
        else:
            result  =   pd.DataFrame(columns=['comp_1', 'comp_2'])

    except Error as e:
        message =   f"Erro ao conectar ao MySQL: {e}"
        # print(message)
        log_and_print(cfg.path_log, message, "error")

    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

    return result

"""
    Get the minimum and maximum id in a table
    :param tablename: name of the table saved in mysql
    :return result: dictionary with minimum and maximum of id in msql table
"""
def get_minmax(cfg, tablename):    
    # global mydb, result
    mydb        =   None
    mycursor    =   None
    result      =   None
    try:
        # Open database connection
        mydb = create_connection_mysql(cfg)

        # prepare a cursor object using cursor() method
        mycursor    =   mydb.cursor()
        
        # Prepare SQL query to read a record into the database.        
        sql =   f"SELECT min(id), max(id) FROM {tablename}"  
        mycursor.execute(sql)
       
        result  =   mycursor.fetchall()
        if len(result) != 0:
            result  =   dict({'min':[item[0] for item in result][0], 'max':[item[1] for item in result][0]})

    except Error as e:
        print( "Error while connecting to MySQL", e )
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

    return result

"""
    Get the item 1, item 2 and similarity in the similarity db
    :param tablename: name of the table saved in mysql
    :param sim: similarity metric
    :return result: pandas DataFrame
"""
def get_dbvalues(cfg, tablename, id=None, limit=None):
    # global mydb, result
    mydb        =   None
    mycursor    =   None
    result      =   None
    try:
        #   Abrir ligação com o banco de dados
        mydb    =   create_connection_mysql(cfg)

        #   Preparar um objeto cursor utilizando o método cursor()
        mycursor    =   mydb.cursor()
        
        #   Preparar consulta SQL para ler um registo na base de dados  
        if id and limit:
            sql =   f"SELECT * FROM {tablename} where id > {id} limit {limit}" #225271|226|227|228|237434  
        else:
            sql =   f"SELECT * FROM {tablename} where id > 224271 limit 1000" #225271|226|227|228|237434 
        # sql = f"SELECT comp_1, comp_2, {sim} FROM {tablename}"
        mycursor.execute(sql)
        result  =   mycursor.fetchall()

        if len(result) != 0:
            #result = pd.DataFrame( np.array(result), columns=['comp_1', 'comp_2',{sim}] )
            result  =   pd.DataFrame( np.array(result)[:,1:3], columns=['comp_1', 'comp_2'] )
        
        # if result:
        #     return pd.DataFrame(result, columns=['comp_1', 'comp_2'])
        return result
    except Error as e:
        message =   f"Erro ao obter valores do banco: {e}"
        print(message)
        log_and_print(cfg.path_log, message, "error")
        return pd.DataFrame()
    
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
    Return all columns from database between 2 list of entries
    :param entry_ids_1: list of entries 1
    :param entry_ids_2: list of entries 2
    :return result: pandas Dataframe
"""
def get_read_all(path_log, entry_ids_1, entry_ids_2):
    
    # global mydb, result
    mydb    =   None
    result  =   None

    # VERSÃO 1
    # list1 = entry_ids_1.tolist()
    # list2 = entry_ids_2.tolist()

    # VERSÃO 2
    # list1 = entry_ids_1.astype(str).tolist() if isinstance(entry_ids_1, np.ndarray) else [str(i) for i in entry_ids_1]
    # list2 = entry_ids_2.astype(str).tolist() if isinstance(entry_ids_2, np.ndarray) else [str(i) for i in entry_ids_2]

    # VERSÃO 4
    # Verificação de inputs
    if entry_ids_1 is None or (hasattr(entry_ids_1, '__len__') and len(entry_ids_1) == 0):
            return pd.DataFrame(columns=['comp_1', 'comp_2', 'sim_lin', 'sim_resnik', 'sim_jc'])
            
    if entry_ids_2 is None or (hasattr(entry_ids_2, '__len__') and len(entry_ids_2) == 0):
        return pd.DataFrame(columns=['comp_1', 'comp_2', 'sim_lin', 'sim_resnik', 'sim_jc'])
    
    # Convert and validate input
    list1   =   np.array(entry_ids_1).flatten().astype(str).tolist()
    list2   =   np.array(entry_ids_2).flatten().astype(str).tolist()

    # Verificar listas vazias
    if not list1 or not list2:
        # return pd.DataFrame()
        return pd.DataFrame(columns=['comp_1', 'comp_2', 'sim_lin', 'sim_resnik', 'sim_jc'])

    try:
        cfg = MyConfiguration.get_instance(ProjectPhase.EVALUATE)
        
        table_name = f"{cfg.tablename}_chebi"

        # Use SQLAlchemy for safe execution
        mydb = create_connection_mysql(cfg)

        # VERSÃO 1
        # format_strings1 = ','.join( ['%s'] * len( list1 ) )
        # format_strings2 = ','.join( ['%s'] * len( list2 ) )
        # sql = "select * from %s where comp_1 in (%s) and comp_2 in (%s)"
        # format_strings1 = format_strings1 % tuple( list1 )
        # format_strings2 = format_strings2 % tuple( list2 )
        # sql = sql % (table_name, format_strings1, format_strings2)
        # result = pd.read_sql_query( sql, con=mydb )

        # VERSÃO 2
        # format_strings1 = ','.join( ['%s'] * len( list1 ) )
        # format_strings2 = ','.join( ['%s'] * len( list2 ) )
        # sql = f"SELECT * FROM {table_name} WHERE comp_1 IN ({format_strings1}) AND comp_2 IN ({format_strings2})"
        # # Execute with parameters to prevent SQL injection
        # result = pd.read_sql_query(sql, con=mydb, params=list1 + list2)

        # VERSÃO 3
        # with mydb.connect() as conn:
        #     # Query parametrizada
        #     query = text(f"""
        #         SELECT * 
        #         FROM `{table_name}` 
        #         WHERE comp_1 IN :ids1 AND comp_2 IN :ids2
        #         OR comp_1 IN :ids2 AND comp_2 IN :ids1
        #     """)
        #     result = pd.read_sql_query(
        #         query, 
        #         conn, 
        #         params={'ids1': tuple(list1), 'ids2': tuple(list2)}
        #     )

        # VERSÃO 4
        # Split large queries to avoid MySQL limits
        max_items   =   500  # MySQL's IN clause limit
        result      =   []
        
        # Formatar valores para segurança
        def format_sql_values(items):
            return ",".join([f"'{item}'" for item in items])


        for i in range(0, len(list1), max_items):
            chunk1  =   list1[i:i+max_items]
            for j in range(0, len(list2), max_items):
                chunk2  =   list2[j:j+max_items]
                
                #   Construir consulta diretamente com valores formatados
                chunk1_str  =   format_sql_values(chunk1)
                chunk2_str  =   format_sql_values(chunk2)

                query = f"""
                    SELECT * 
                    FROM `{table_name}` 
                    WHERE (comp_1 IN ({chunk1_str}) AND comp_2 IN ({chunk2_str}))
                    OR (comp_1 IN ({chunk2_str}) AND comp_2 IN ({chunk1_str}))
                """
                
                chunk_result = pd.read_sql_query(
                    query, 
                    mydb, 
                    # params={'ids1': tuple(chunk1), 'ids2': tuple(chunk2)}
                )
                result.append(chunk_result)

    except Error as e:
        message =   f"Erro ao acessar MySQL: {e}"
        print(message)
        log_and_print(path_log, message, "error")
        #   Versão 3
        #return pd.DataFrame()
        return pd.DataFrame(columns=['comp_1', 'comp_2', 'sim_lin', 'sim_resnik', 'sim_jc'])
    
    finally:
        if mydb and mydb.is_connected():
            mydb.close()

    # return result
    # return pd.concat(result) if result else pd.DataFrame()
    #   Fallback final se tudo falhar
    return pd.concat(result) if result else pd.DataFrame(columns=['comp_1', 'comp_2', 'sim_lin', 'sim_resnik', 'sim_jc'])

"""
    Drop duplicates from table
    :param tablename: name of the table saved in mysql
"""
def drop_duplicates(cfg, tablename): 
    # global mydb
    mydb        =   None
    mycursor    =   None
    try:
        #   Abrir ligação com o banco de dados
        mydb    =   create_connection_mysql(cfg)
        #   Preparar um objeto cursor utilizando o método cursor()
        mycursor    =   mydb.cursor()
        
        #   Preparar consulta SQL para ler um registo na base de dados        
        sql =   f"delete t1 from {tablename} t1 inner join {tablename} t2 \
            where t1.id < t2.id and t1.comp_1 = t2.comp_1 and t1.comp_2 = t2.comp_2;"
        mycursor.execute( sql )

        message =   f"Os duplicados de {tablename} foram removidos"
        print(message)
        log_and_print(cfg.path_log, message, "success")
   
    except Error as e:
        print( "Error while connecting to MySQL", e )
    finally:
        if mydb and mydb.is_connected():
            if mycursor:
                mycursor.close()
            mydb.close()

"""
    Realiza o backup de todas as tabelas de um database MySQL
    Salvando cada tabela em CSV + dump completo em SQL
    :param cfg: objeto de configuração (MyConfiguration)
    """
def backup_database(cfg):
    path_log    =   cfg.path_log

    #   Diretório base do backup
    backup_dir  =   cfg.dir_04_kb_backup
    timestamp   =   datetime.now().strftime("%Y%m%d_%H%M%S")
    
    dir_backup_base =   os.path.join(backup_dir, f"backup_{timestamp}")
    dir_backup_set  =   os.path.join(dir_backup_base, "dataset_csv")

    os.makedirs(dir_backup_base, exist_ok=True)
    os.makedirs(dir_backup_set, exist_ok=True)

    # db_config = {
    #     'host': cfg.host,
    #     'user': cfg.user,
    #     'password': cfg.password,
    #     'database': cfg.database
    # }

    try:
        # Conectar ao MySQL
        connection = connector.connect(
            host=cfg.host,
            user=cfg.user,
            password=cfg.password,
            database=cfg.database
        )
        cursor = connection.cursor()

        #   1. Exportar tabelas individuais em CSV
        cursor.execute("SHOW TABLES")
        tables  =   [table[0] for table in cursor.fetchall()]

        for table in tables:
            message =   f"Exportando tabela: {table}"
            # print(message)
            log_and_print(path_log, message, "normal")

            cursor.execute(f"SELECT * FROM {table}")
            result  =   cursor.fetchall()

            #   Obter nomes das colunas
            cursor.execute(f"SHOW COLUMNS FROM {table}")
            columns =   [col[0] for col in cursor.fetchall()]

            #   Salvar em CSV
            df  =   pd.DataFrame(result, columns=columns)
            csv_path = os.path.join(dir_backup_set, f"{table}.csv")
            df.to_csv(csv_path, index=False)

        # 2. Backup completo do banco em SQL (usando mysqldump)
        dump_path = os.path.join(dir_backup_base, "full_dump.sql")
        os.system(
            f"mysqldump -h {cfg.host} -u {cfg.user} -p{cfg.password} {cfg.database} > {dump_path}"
        )

        message =   f"Backup completo salvo em: {dir_backup_base}"
        # print(message)
        log_and_print(path_log, message, "success")

    except connector.Error as err:
        message =   f"Erro no MySQL durante backup: {err}"
        # print(message)
        log_and_print(path_log, message, "error")

    finally:
         if connection and connection.is_connected():
            if cursor:
                cursor.close()
            connection.close()