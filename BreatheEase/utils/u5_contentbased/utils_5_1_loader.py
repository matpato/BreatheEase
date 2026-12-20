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
import logging

from utils.u0_system.utils_0_1_prints import log_and_print

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, config):
        self.config         =   config
        self.file_path      =   config.path_05_contentbased_articles_csv_file
        self.sample_size    =   config.sample_size
        self.path_log       =   config.path_log

    """
        Objetivo:
            Carrega e prepara os dados
    """
    def load_data(self):
        logger.info(f"Carregando dados de {self.file_path}")
        
        try:
            df  =   pd.read_csv(self.file_path)
            # df  =   df[df['Idioma'] == 'eng'].copy()
            df  =   df[df['Idioma'].isin(self.config.allowed_languages)].copy()
            
            #   Amostragem para lidar com grandes datasets
            if self.sample_size < 1.0:
                df  =   df.sample(frac=self.sample_size, random_state=42)
                message =   f"Amostra de {len(df)} artigos carregada"
                if self.path_log is None:
                    logger.info(message)
                else:
                    log_and_print(self.path_log, message, "info")
            return df
        except Exception as e:
            message =   f"Erro ao carregar dados: {str(e)}"
            if self.path_log is None:
                logger.error(message)
            else:
                log_and_print(self.path_log, message, "error")
            raise e
    
    """
    Objetivo:
        Divide os dados em conjuntos de treino e teste
    """
    def train_test_split(self, df, test_size=0.2, random_state=42):
        
        return train_test_split(
            df, test_size=test_size, random_state=random_state
        )