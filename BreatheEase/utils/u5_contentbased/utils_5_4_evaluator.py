import numpy as np
import logging
from typing import Dict, Any
import pandas as pd
import random
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.u0_system.utils_0_1_prints import log_and_print

logger = logging.getLogger(__name__)

class RecommenderEvaluator:
    def __init__(self, config):
        self.config     =   config
        self.path_log   =   config.path_log
    
    """
        Objetivo:
            Avalia o desempenho do modelo usando uma abordagem prática e robusta
    """    
    def evaluate(self, recommender, df):
        message ="Avaliando modelo com abordagem prática..."
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "normal")
        
        #   Métricas de avaliação
        similarity_scores   =   []
        success_count       =   0
        #   Número de testes baseado no tamanho do dataset
        total_tests         =   min(20, len(df))
        diversity_scores    =   []
        
        #   Selecionar artigos para teste que sabemos que existem no DataFrame
        test_indices    =   self._select_test_indices(df, total_tests)
        
        for idx in test_indices:
            try:
                test_article    =   df.iloc[idx]
                
                #   Gerar recomendações
                recommendations =   recommender.recommend(test_article['Título'], top_k=5)
                
                if recommendations and len(recommendations) > 0:
                    #   Calcular similaridade média
                    avg_similarity  =   np.mean([rec.get('Similaridade', 0) for rec in recommendations])
                    similarity_scores.append(avg_similarity)
                    
                    #   Calcular diversidade (similaridade entre as recomendações)
                    diversity   =   self._calculate_diversity(recommendations, df)
                    diversity_scores.append(diversity)
                    
                    success_count += 1
                    message =   f"Teste bem-sucedido para: {test_article['Título']}"
                    if self.path_log is None:
                        logger.debug(message)
                    else:
                        log_and_print(self.path_log, message, "success")
            except Exception as e:
                message =   f"Erro ao avaliar artigo {test_article['Título'] if 'test_article' in locals() else 'unknown'}: {str(e)}"
                if self.path_log is None:
                    logger.debug(message)
                else:
                    log_and_print(self.path_log, message, "error")
                continue
        
        #   Calcular métricas
        metrics =   {
            'mean_similarity': np.mean(similarity_scores) if similarity_scores else 0,
            'success_rate': success_count / total_tests if total_tests > 0 else 0,
            'total_tests': total_tests,
            'successful_tests': success_count,
            'diversity': np.mean(diversity_scores) if diversity_scores else 0
        }
        
        message =   f"Avaliação concluída: {metrics}"
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "info")
        return metrics
    
    """
        Objetivo:
            Seleciona índices de artigos para teste que estão presentes no DataFrame
    """
    def _select_test_indices(self, df, n):
        #   Garantir que não se seleciona mais que o disponível
        n   =   min(n, len(df))
        
        #   Selecionar aleatoriamente, mas garantir diversidade
        indices =   list(range(len(df)))
        random.shuffle(indices)
        
        return indices[:n]
    
    """
        Objetivo:
            Calcula a diversidade entre as recomendações
    """
    def _calculate_diversity(self, recommendations, df):
        if len(recommendations) <= 1:
            return 0
        
        try:
            #   Extrair textos das recomendações
            rec_texts   =   []
            for rec in recommendations:
                #   Encontrar o artigo completo no DataFrame
                matching_articles   =   df[df['Título'] == rec['Título']]
                if not matching_articles.empty:
                    rec_texts.append(matching_articles.iloc[0]['texto_combinado'])
            
            if len(rec_texts) <= 1:
                return 0
                
            #   Calcular similaridade entre os textos recomendados
            vectorizer          =   TfidfVectorizer(max_features=1000)
            tfidf_matrix        =   vectorizer.fit_transform(rec_texts)
            similarity_matrix   =   cosine_similarity(tfidf_matrix)
            
            #   A diversidade é 1 - similaridade média (excluindo diagonal)
            np.fill_diagonal(similarity_matrix, 0)
            non_zero_elements   =   similarity_matrix[similarity_matrix > 0]
            
            if len(non_zero_elements) > 0:
                mean_similarity =   np.mean(non_zero_elements)
                return 1 - mean_similarity
            else:
                #   Máxima diversidade se não houver similaridade
                return 1
                
        except Exception as e:
            message =   f"Erro ao calcular diversidade: {str(e)}"
            if self.path_log is None:
                logger.debug(message)
            else:
                log_and_print(self.path_log, message, "error")
            return 0