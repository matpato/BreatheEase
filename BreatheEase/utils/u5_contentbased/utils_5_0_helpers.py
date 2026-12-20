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
import re
import logging
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import json
from datetime import datetime
import os
import pickle
import hashlib
import time
import glob

from utils.u0_system.utils_0_1_prints import log_and_print
logger = logging.getLogger(__name__)


"""
    Objetivo:
        Configura o sistema de logging
    Args:
        log_level: Nível de log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
"""
def setup_logging(config, log_level: str = "INFO"):
    os.makedirs(os.path.dirname(config.path_log_contentbased), exist_ok=True)
    logging.basicConfig(
        level   =   getattr(logging, log_level),
        format  =   '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers    =   [
            logging.FileHandler(config.path_log_contentbased),
            logging.StreamHandler()
        ]
    )

"""
    Objetivo:
        Guarda as recomendações em um arquivo CSV com carimbo temporal
    Args:
        path_log: Caminho para o ficheiro de log
        recommendations_data: Lista de dicionários com dados das recomendações
        base_filename: Nome base do arquivo de saída (sem extensão)
"""
def save_recommendations(recommendations_data: List[Dict[str, Any]], config, combine = None):
    try:
        #   Obter configurações
        file_path   =   config.path_05_contentbased_recommendations_csv_file
        path_log    =   config.path_log
        timestamp   =   config.timestamp
        
        #   Criar Pasta
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        #   Converter para DataFrame
        df  =   pd.DataFrame(recommendations_data)
        
        #   Ordenar colunas para melhor legibilidade
        column_order    =   [
            'ID_Alvo', 'Titulo_Alvo', 'Autores_Alvo', 'Data_Publicacao_Alvo',
            'ID_Recomendacao', 'Titulo_Recomendacao', 'Autores_Recomendacao', 
            'Data_Publicacao_Recomendacao', 'Similaridade', 'Data_Geracao'
        ]
        
        #   Manter apenas as colunas presentes nos dados
        available_columns   =   [col for col in column_order if col in df.columns]
        df  =   df[available_columns]
        
        #   Separar nome e extensão
        base, ext   =   os.path.splitext(file_path)

        #   Adicionar carimbo temporal ao nome do arquivo
        # timestamp   =   datetime.now().strftime("%Y%m%d_%H%M%S")
        if combine is None:
            filename    =   f"{base}_{timestamp}{ext}"
        else:
           filename    =   f"{base}_{combine}_{timestamp}{ext}"    
        
        #   Guardar CSV     
        df.to_csv(filename, index=False, encoding='utf-8')

        message =   f"Recomendações salvas em {filename}"
        if path_log is None:
            logger.info(message)
        else:
            log_and_print(path_log, message, "info")
        return filename
        
    except Exception as e:
        message =   f"Erro ao salvar recomendações: {str(e)}"
        if path_log is None:
            logger.error(message)
        else:
            log_and_print(path_log, message, "error")
        return None

"""
    Objetivo:
        Salva as métricas de avaliação em um arquivo JSON com carimbo temporal
    Args:
        metrics: Dicionário com as métricas
        base_filename: Nome base do arquivo de saída (sem extensão)
"""
def save_metrics(metrics: Dict[str, Any], config, combine = None):
    try:
        #   Obter configurações
        file_path   =   config.path_05_contentbased_metrics_json_file
        path_log    =   config.path_log
        timestamp   =   config.timestamp

        #   Criar Pasta
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        #   Separar nome e extensão
        base, ext   =   os.path.splitext(file_path)

        #   Adicionar carimbo temporal ao nome do arquivo
        # timestamp   =   datetime.now().strftime("%Y%m%d_%H%M%S")
        if combine is None:
            filename    =   f"{base}_{timestamp}{ext}"
        else:
           filename    =   f"{base}_{combine}_{timestamp}{ext}"

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4, ensure_ascii=False)

        message =   f"Avaliação das métricas guardadas em {filename}"
        if path_log is None:
            logger.info(message)
        else:
            log_and_print(path_log, message, "info")
        return filename

    except Exception as e:
        message =   f"Erro ao guardar métricas avaliadas: {str(e)}"
        if path_log is None:
            logger.error(message)
        else:
            log_and_print(path_log, message, "error")
        return None
    
class RecommendationCache:
    def __init__(self, config):
        self.config     =   config
        self.cache_dir  =   config.dir_05_contentbased_cache
        self.path_log   =   config.path_log
        os.makedirs(self.cache_dir, exist_ok=True)
    
    """
        Objetivo:
            Gera chave única para o cache
    """
    def _get_cache_key(self, target_title, top_k, config_params):
        key_str =   f"{target_title}_{top_k}_{str(config_params)}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    """
        Objetivo:
            Recupera recomendações do cache
    """
    def get_cached_recommendations(self, target_title, top_k, config_params):
        cache_key   =   self._get_cache_key(target_title, top_k, config_params)
        cache_file  =   os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        if os.path.exists(cache_file):
            try:
                #   Verificar se o cache ainda é válido (24 horas)
                if time.time() - os.path.getmtime(cache_file) < 86400:
                    with open(cache_file, 'rb') as f:
                        return pickle.load(f)
                else:
                    os.remove(cache_file)  #    Remover cache expirado
            except Exception as e:
                message =   f"Erro ao carregar cache: {str(e)}"
                if self.path_log is None:
                    logger.warning(message)
                else:
                    log_and_print(self.path_log, message, "warning")
                return None
        return None
    
    """
        Objetivo:
            Guarda recomendações no cache
    """
    def save_to_cache(self, recommendations, target_title, top_k, config_params):
        cache_key   =   self._get_cache_key(target_title, top_k, config_params)
        cache_file  =   os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(recommendations, f)
        except Exception as e:
            message =   f"Erro ao guardar cache: {str(e)}"
            if self.path_log is None:
                logger.warning(message)
            else:
                log_and_print(self.path_log, message, "warning")

    """
        Objetivo:
            Limpa cache expirado (mais antigo que ttl segundos)    
        Args:
            ttl: Time-to-live em segundos (padrão: 24 horas)
        """
    def clean_expired_cache(self, ttl=86400):
        try:
            current_time    =   time.time()
            cache_files     =   glob.glob(os.path.join(self.cache_dir, "*.pkl"))
            
            expired_count   =   0
            for cache_file in cache_files:
                file_age    =   current_time - os.path.getmtime(cache_file)
                if file_age > ttl:
                    os.remove(cache_file)
                    expired_count += 1
            
            if expired_count > 0:
                message =   f"Limpeza de cache: {expired_count} ficheiros expirados removidos"
                if self.path_log is None:
                    logger.info(message)
                else:
                    log_and_print(self.path_log, message, "info")
            else:
                message =   "Nenhum ficheiro de cache expirado encontrado"
                if self.path_log is None:
                    logger.info(message)
                else:
                    log_and_print(self.path_log, message, "info")
            return expired_count
        except Exception as e:
            message =   f"Erro ao limpar cache expirado: {str(e)}"
            if self.path_log is None:
                logger.error(message)
            else:
                log_and_print(self.path_log, message, "error")
            return 0
        

class PerformanceMonitor:
    def __init__(self):
        self.metrics = {
            'processing_times': [],
            'cache_hits': 0,
            'cache_misses': 0,
            'memory_usage': []
        }
        self.start_time = None
    
    def start_timer(self):
        self.start_time = time.time()
    
    def record_time(self, operation_name):
        if self.start_time:
            elapsed = time.time() - self.start_time
            self.metrics['processing_times'].append({
                'operation': operation_name,
                'time_seconds': elapsed,
                'timestamp': datetime.now().isoformat()
            })
            self.start_time = time.time()  # Reset para a próxima operação
    
    def record_memory(self, memory_usage_mb):
        self.metrics['memory_usage'].append({
            'memory_mb': memory_usage_mb,
            'timestamp': datetime.now().isoformat()
        })
    
    def cache_hit(self):
        self.metrics['cache_hits'] += 1
    
    def cache_miss(self):
        self.metrics['cache_misses'] += 1
    
    def get_cache_efficiency(self):
        total = self.metrics['cache_hits'] + self.metrics['cache_misses']
        return self.metrics['cache_hits'] / total if total > 0 else 0
    
    def save_performance_report(self, config):
        try:
           #   Obter configurações
            file_path   =   config.path_05_contentbased_performance_json_file
            path_log    =   config.path_log
            timestamp   =   config.timestamp 

            report = {
                'total_operations': len(self.metrics['processing_times']),
                'total_time_seconds': sum([op['time_seconds'] for op in self.metrics['processing_times']]),
                'average_time_per_operation': np.mean([op['time_seconds'] for op in self.metrics['processing_times']]) 
                if self.metrics['processing_times'] else 0,
                'cache_efficiency': self.get_cache_efficiency(),
                'cache_hits': self.metrics['cache_hits'],
                'cache_misses': self.metrics['cache_misses'],
                'detailed_metrics': self.metrics,
                'generated_at': datetime.now().isoformat()
            }
            
            #   Criar Pasta
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
            #   Separar nome e extensão
            base, ext   =   os.path.splitext(file_path)

            #   Adicionar carimbo temporal ao nome do arquivo
            # timestamp   =   datetime.now().strftime("%Y%m%d_%H%M%S")
            filename    =   f"{base}_{timestamp}{ext}"
            
            with open(filename, 'w') as f:
                json.dump(report, f, indent=4)
            
            message =   f"Relatório de desempenho salvo em {filename}"
            if path_log is None:
                logger.info(message)
            else:
                log_and_print(path_log, message, "info")
            return filename
        except Exception as e:
            message =   f"Erro ao salvar relatório de desempenho: {str(e)}"
            if path_log is None:
                logger.error(message)
            else:
                log_and_print(path_log, message, "error")
            return None