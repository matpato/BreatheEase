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

import re
import pandas as pd
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import logging
from multiprocessing import Pool, cpu_count
import os
from functools import partial

from utils.u0_system.utils_0_1_prints import log_and_print

logger = logging.getLogger(__name__)

"""
    Objetivo:
        Pré-processamento de texto 
            (versão global para multiprocessing)
"""
def preprocess_text_global(text, stop_words, stemmer):
    if pd.isna(text):
        return ""
        
    text    =   str(text).lower()
    #   Remove pontuação
    text    =   re.sub(r'[^\w\s]', '', text)
    #   Remove números
    text    =   re.sub(r'\d+', '', text)
    #   Remove espaços extras
    text    =   re.sub(r'\s+', ' ', text).strip()

    #   Tokenização e remoção de stopwords (com fallback)
    try:
        tokens  =   word_tokenize(text)
    except:
        #   Fallback para split simples se word_tokenize falhar
        tokens  =   text.split()
        
    tokens  =   [word for word in tokens if word not in stop_words]
    
    #   Stemming
    tokens  =   [stemmer.stem(word) for word in tokens]
    
    return ' '.join(tokens)
    
"""
    Objetivo:
        Função global para processar uma parte do DataFrame
"""
def process_part(part, stop_words, stemmer):
    part = part.copy()
    part['processed_title']     =   part['Título'].apply(lambda x: preprocess_text_global(x, stop_words, stemmer))
    part['processed_abstract']  =   part['Resumo'].apply(lambda x: preprocess_text_global(x, stop_words, stemmer))
    part['texto_combinado']     =   part['processed_title'] + " " + part['processed_abstract']
    return part

class TextProcessor:
    def __init__(self, config):
        self.config     =   config
        self.path_log   =   config.path_log
        try:
            self.stop_words =   set(stopwords.words('english'))
            self.stemmer    =   PorterStemmer()
        except Exception as e:
            message =   f"Erro ao carregar recursos NLTK: {e}"
            if self.path_log is None:
                logger.warning(message)
            else:
                log_and_print(self.path_log, message, "warning")
            
            self.stop_words =   set()
            self.stemmer    =   PorterStemmer()
        
    """
        Objetivo:
            Pré-processamento de texto
    """
    def preprocess_text(self, text): 
        return preprocess_text_global(text, self.stop_words, self.stemmer)
        
    """
        Objetivo:
            Combina título e resumo em um único campo
    """
    def prepare_text_data(self, df):
        if self.path_log is None:
            logger.info("Pré-processando texto...")
        else:
            log_and_print(self.path_log, "Pré-processando texto...", "normal")
                
        df['processed_title']       =   df['Título'].apply(self.preprocess_text)
        df['processed_abstract']    =   df['Resumo'].apply(self.preprocess_text)
        df['texto_combinado']       =   df['processed_title'] + " " + df['processed_abstract']
        return df
    
    """
        Objetivo:
            Versão paralelizada do prepare_text_data
    """
    def prepare_text_data_parallel(self, df):
        message =   "Pré-processando texto em paralelo..."
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "normal")
        
        #   Determinar número de processos (max = 8 processos)
        n_processes =   min(cpu_count(), 8)
        
        #   Dividir o DataFrame em partes para processamento paralelo
        df_parts    =   np.array_split(df, n_processes)
        
        #   Criar uma função parcial com os argumentos fixos
        process_partial =   partial(process_part, stop_words=self.stop_words, stemmer=self.stemmer)
        
        #   Processar em paralelo
        with Pool(processes=n_processes) as pool:
            results =   pool.map(process_partial, df_parts)
        
        #   Combinar resultados
        df  =   pd.concat(results, ignore_index=True)
        return df