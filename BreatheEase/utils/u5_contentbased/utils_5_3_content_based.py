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

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.decomposition import TruncatedSVD
import pandas as pd
import numpy as np
import logging
import re

from utils.u0_system.utils_0_1_prints import log_and_print

logger = logging.getLogger(__name__)

class ContentBasedRecommender:
    def __init__(self, config):
        self.config         =   config
        self.path_log       =   config.path_log
        self.vectorizer     =   None
        self.svd            =   None
        self.tfidf_matrix   =   None
        self.cosine_sim     =   None
        self.df             =   None
    
    """
        Objetivo:
            Treina o modelo baseado em conteúdo
    """
    def train(self, df):
        message =   "Treinando modelo baseado em conteúdo..."
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "normal")
        
        self.df = df.reset_index(drop=True)
        
        #   Configurar TF-IDF Vectorizer
        self.vectorizer =   TfidfVectorizer(
            stop_words='english',
            ngram_range=tuple(map(int, self.config.ngram_range)),
            min_df=int(self.config.min_df),
            max_df=float(self.config.max_df),
            max_features=int(self.config.max_features)
        )
        
        #   Aplicar TF-IDF
        self.tfidf_matrix   =   self.vectorizer.fit_transform(df['texto_combinado'])
        
        #   Redução de dimensionalidade para datasets grandes
        use_svd =   self.tfidf_matrix.shape[1] > 1000
        if use_svd:
            n_components        =   min(100, self.tfidf_matrix.shape[1] - 1)
            self.svd            =   TruncatedSVD(n_components=n_components, random_state=42)
            self.tfidf_matrix   =   self.svd.fit_transform(self.tfidf_matrix)
            logger.info(f"Reduzida dimensionalidade para {n_components} componentes")
        
        # Calcular similaridade
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        
        message =   "Modelo baseado em conteúdo treinado com sucesso"
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "success")

    """
        Objetivo:
            Gera recomendações para um artigo específico
    """
    def recommend(self, target_title, top_k=5, user_id=None):
        if self.df is None or self.cosine_sim is None:
            log_and_print(self.path_log, "Modelo não treinado", "error")
            raise ValueError("Modelo não treinado")
            
        #   Encontrar índice do artigo alvo
        idx =   self._find_article_index(target_title)
        
        if idx is None:
            log_and_print(self.path_log, f"Artigo não encontrado: {target_title}", "error")
            raise ValueError(f"Artigo não encontrado: {target_title}")
        
        #   Obter similaridades
        sim_scores  =   list(enumerate(self.cosine_sim[idx]))
        sim_scores  =   sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        #   Filtrar e selecionar
        threshold       =   float(self.config.similarity_threshold)
        valid_scores    =   [(i, score) for i, score in sim_scores 
                       if i != idx and score > threshold]
        
        #   Selecionar top_k
        top_scores      =   valid_scores[:top_k]
        artigo_indices  =   [i for i, _ in top_scores]
        
        #   Retornar resultados
        results                 =   self.df.iloc[artigo_indices].copy()
        results['Similaridade'] =   [score for _, score in top_scores]
        
        return results[['ID', 'Título', 'Autores (com e-mails)', 'Data de Publicação', 'Similaridade']].to_dict('records')
    
    """
        Objetivo:
            Encontra o índice de um artigo pelo título usando busca flexível
    """
    def _find_article_index(self, title):
        clean_target    =   self._preprocess_title(title)
        
        #   Primeira tentativa: correspondência exata
        for i, row_title in enumerate(self.df['Título']):
            if clean_target == self._preprocess_title(row_title):
                return i
                
        #   Segunda tentativa: correspondência parcial
        for i, row_title in enumerate(self.df['Título']):
            if clean_target in self._preprocess_title(row_title):
                return i
                
        #   Terceira tentativa: correspondência inversa
        for i, row_title in enumerate(self.df['Título']):
            if self._preprocess_title(row_title) in clean_target:
                return i
                
        #   Quarta tentativa: busca por palavras-chave
        target_words    =   set(clean_target.split())
        for i, row_title in enumerate(self.df['Título']):
            title_words =   set(self._preprocess_title(row_title).split())
            if target_words.intersection(title_words):
                return i
                
        return None
    
    """
        Objetivo:
            Pré-processa o título para comparação
    """
    def _preprocess_title(self, title):
        return str(title).lower().strip()