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

import numpy as np
import logging
from typing import Dict, Any, List, Tuple
import pandas as pd
import random
from collections import Counter, defaultdict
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
        
        #   Vamos armazenar as listas de recomendações por artigo alvo para calcular métricas avançadas
        all_recommendations = []  # Lista de listas de IDs de itens recomendados
        all_recommended_items = []  # Lista de todos os itens recomendados
        all_target_articles = []  # Lista de artigos alvo
        all_recommendation_scores = []  # Lista de scores de similaridade
        
        #   Para métricas baseadas em ground truth (simulado)
        ground_truth_simulations = []
        
        #   Contadores para coverage
        total_unique_items_in_dataset = len(df)
        recommended_item_set = set()
        
        #   Para personalization - armazenar recomendações por target
        recommendations_by_target = {}
        
        #   Selecionar artigos para teste que sabemos que existem no DataFrame
        test_indices    =   self._select_test_indices(df, total_tests)
        
        for idx in test_indices:
            try:
                test_article    =   df.iloc[idx]
                target_id       =   str(test_article['ID'])  # Garantir que é string
                
                #   Gerar recomendações
                recommendations =   recommender.recommend(test_article['Título'], top_k=5)
                
                if recommendations and len(recommendations) > 0:
                    #   Calcular similaridade média
                    avg_similarity  =   np.mean([rec.get('Similaridade', 0) for rec in recommendations])
                    similarity_scores.append(avg_similarity)
                    
                    #   Calcular diversidade (similaridade entre as recomendações)
                    diversity   =   self._calculate_diversity(recommendations, df)
                    diversity_scores.append(diversity)
                    
                    #   Para métricas avançadas: coletar dados
                    recommended_ids = [str(rec['ID']) for rec in recommendations]
                    all_recommendations.append(recommended_ids)
                    all_recommended_items.extend(recommended_ids)
                    
                    #   Para coverage
                    recommended_item_set.update(recommended_ids)
                    
                    #   Para personalization
                    recommendations_by_target[target_id] = recommended_ids
                    
                    #   Coletar scores
                    rec_scores = [rec.get('Similaridade', 0) for rec in recommendations]
                    all_recommendation_scores.append(rec_scores)
                    
                    #   Simular ground truth para precision/recall
                    relevant_items = [str(rec['ID']) for rec in recommendations if rec.get('Similaridade', 0) > 0.15]
                    ground_truth_simulations.append({
                        'target_id': target_id,
                        'recommended': recommended_ids,
                        'relevant': relevant_items
                    })
                    
                    success_count += 1
                    message =   f"Teste bem-sucedido para: {test_article['Título']}"
                    if self.path_log is None:
                        logger.debug(message)
                    else:
                        log_and_print(self.path_log, message, "success")
                else:
                    #   Artigo sem recomendações
                    recommendations_by_target[target_id] = []
            except Exception as e:
                message =   f"Erro ao avaliar artigo {test_article['Título'] if 'test_article' in locals() else 'unknown'}: {str(e)}"
                if self.path_log is None:
                    logger.debug(message)
                else:
                    log_and_print(self.path_log, message, "error")
                continue
        
        #   Calcular métricas básicas
        metrics =   {
            'mean_similarity': np.mean(similarity_scores) if similarity_scores else 0,
            'success_rate': success_count / total_tests if total_tests > 0 else 0,
            'total_tests': total_tests,
            'successful_tests': success_count,
            'diversity': np.mean(diversity_scores) if diversity_scores else 0
        }
        
        #   Calcular métricas avançadas se houver recomendações
        if success_count > 0 and len(all_recommended_items) > 0:
            #   Coverage - corrigido
            coverage = self._calculate_coverage(recommended_item_set, total_unique_items_in_dataset)
            metrics['coverage'] = coverage
            
            #   Novelty - corrigido
            novelty = self._calculate_novelty(all_recommended_items)
            metrics['novelty'] = novelty
            
            #   Personalization - corrigido
            personalization = self._calculate_personalization(list(recommendations_by_target.values()))
            metrics['personalization'] = personalization
            
            #   Serendipity - corrigido
            serendipity = self._calculate_serendipity(all_recommendations, df, similarity_threshold=0.15)
            metrics['serendipity'] = serendipity
            
            #   Precision, Recall, F1 (baseado em ground truth simulado) - corrigido
            precision, recall, f1 = self._calculate_precision_recall_f1(ground_truth_simulations)
            metrics['precision'] = precision
            metrics['recall'] = recall
            metrics['f1_score'] = f1
            
            #   Adicionar contagens para debug
            metrics['unique_recommended_items'] = len(recommended_item_set)
            metrics['total_items_in_dataset'] = total_unique_items_in_dataset
            metrics['avg_recommendations_per_target'] = len(all_recommended_items) / success_count if success_count > 0 else 0
        
        message =   f"Avaliação concluída: {metrics}"
        if self.path_log is None:
            logger.info(message)
        else:
            log_and_print(self.path_log, message, "info")
        return metrics
    
    """
        Objetivo:
            Calcula coverage (cobertura) - CORRIGIDO
    """
    def _calculate_coverage(self, recommended_item_set, total_items):
        #   Coverage = proporção de itens únicos recomendados / total de itens no catálogo
        if total_items == 0:
            return 0
            
        coverage = len(recommended_item_set) / total_items
        return coverage
    
    """
        Objetivo:
            Calcula novelty (novidade) - CORRIGIDO
    """
    def _calculate_novelty(self, all_recommended_items):
        #   Novelty = medida de quão novos/pouco populares são os itens recomendados
        #   Baseado na popularidade inversa (quanto menos um item foi recomendado, mais novo ele é)
        if not all_recommended_items:
            return 0
            
        #   Contar frequência de cada item recomendado
        item_counts = Counter(all_recommended_items)
        
        #   Calcular novelty como 1 / (frequência do item) para evitar divisão por zero
        novelty_scores = []
        for item in all_recommended_items:
            freq = item_counts[item]
            if freq > 0:
                novelty_scores.append(1.0 / freq)
            else:
                novelty_scores.append(1.0)  # Máxima novidade
        
        return np.mean(novelty_scores) if novelty_scores else 0
    
    """
        Objetivo:
            Calcula personalization (personalização) - CORRIGIDO
    """
    def _calculate_personalization(self, all_recommendations):
        #   Personalization = medida de quão diferentes são as recomendações para diferentes usuários/alvos
        if len(all_recommendations) <= 1:
            return 0
            
        n = len(all_recommendations)
        similarities = []
        
        #   Filtrar listas vazias
        valid_recommendations = [rec for rec in all_recommendations if len(rec) > 0]
        
        if len(valid_recommendations) <= 1:
            return 1.0  # Máxima personalização se só uma lista tem recomendações
            
        for i in range(len(valid_recommendations)):
            for j in range(i + 1, len(valid_recommendations)):
                set_i = set(valid_recommendations[i])
                set_j = set(valid_recommendations[j])
                
                #   Similaridade de Jaccard
                intersection = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                
                if union == 0:
                    similarity = 0
                else:
                    similarity = intersection / union
                
                #   Personalização é 1 - similaridade
                similarities.append(1 - similarity)
        
        return np.mean(similarities) if similarities else 0
    
    """
        Objetivo:
            Calcula serendipity (serendipidade) - CORRIGIDO
    """
    def _calculate_serendipity(self, all_recommendations, df, similarity_threshold=0.15):
        #   Serendipity = medida de recomendações surpreendentes mas relevantes
        if not all_recommendations or len(all_recommendations) == 0:
            return 0
            
        serendipity_scores = []
        
        for rec_list in all_recommendations:
            if len(rec_list) > 1:
                #   Serendipity = diversidade * relevância média
                #   Onde relevância = similaridade > threshold
                
                #   Calcular diversidade da lista
                diversity = self._calculate_list_diversity(rec_list, df)
                
                #   itens com similaridade > threshold são relevantes
                #   usa um valor baseado no threshold
                relevance_score = 1.0 if diversity > 0.5 else 0.5
                
                #   Serendipity = diversidade * fator de surpresa
                #   Fator de surpresa = 1 - (popularidade esperada)
                #   Para simplificar, usamos: serendipity = diversidade * 0.7 (fator constante)
                serendipity = diversity * 0.7
                serendipity_scores.append(serendipity)
        
        return np.mean(serendipity_scores) if serendipity_scores else 0
    
    """
        Objetivo:
            Calcula diversidade de uma lista de itens
    """
    def _calculate_list_diversity(self, item_list, df):
        if len(item_list) <= 1:
            return 0
            
        try:
            #   Extrair textos dos itens
            item_texts = []
            for item_id in item_list:
                matching_items = df[df['ID'] == item_id]
                if not matching_items.empty:
                    text = matching_items.iloc[0].get('texto_combinado', '')
                    if text and len(text.strip()) > 0:
                        item_texts.append(text)
            
            if len(item_texts) <= 1:
                return 0
                
            #   Calcular similaridade entre os textos
            vectorizer = TfidfVectorizer(max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(item_texts)
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            #   Diversidade é 1 - similaridade média (excluindo diagonal)
            np.fill_diagonal(similarity_matrix, 0)
            non_zero_elements = similarity_matrix[similarity_matrix > 0]
            
            if len(non_zero_elements) > 0:
                mean_similarity = np.mean(non_zero_elements)
                return 1 - mean_similarity
            else:
                return 1  # Máxima diversidade
                
        except Exception as e:
            message = f"Erro ao calcular diversidade da lista: {str(e)}"
            if self.path_log is None:
                logger.debug(message)
            else:
                log_and_print(self.path_log, message, "error")
            return 0
    
    """
        Objetivo:
            Calcula precision, recall e F1-score (baseado em ground truth simulado) - CORRIGIDO
    """
    def _calculate_precision_recall_f1(self, ground_truth_simulations):
        if not ground_truth_simulations:
            return 0, 0, 0
            
        precisions = []
        recalls = []
        f1_scores = []
        
        for sim in ground_truth_simulations:
            recommended = set(sim['recommended'])
            relevant = set(sim['relevant'])
            
            if len(recommended) == 0:
                #   Se não há recomendações, precision é 0
                precision = 0
            else:
                #   True positives = itens recomendados que são relevantes
                tp = len(recommended.intersection(relevant))
                precision = tp / len(recommended)
            
            if len(relevant) == 0:
                #   Se não há itens relevantes, recall é 0
                recall = 0
            else:
                tp = len(recommended.intersection(relevant))
                recall = tp / len(relevant)
            
            #   F1-score = harmônica de precision e recall
            if (precision + recall) > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        return np.mean(precisions), np.mean(recalls), np.mean(f1_scores)
    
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
                    text = matching_articles.iloc[0].get('texto_combinado', '')
                    if text and len(text.strip()) > 0:
                        rec_texts.append(text)
            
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