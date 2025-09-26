import pandas as pd
import numpy as np
import configparser
import pickle
from typing import Dict, List
import json
import os
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings("ignore")

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print

class Evaluator:
    """
        Inicializa o avaliador de modelos com validações aprimoradas
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
    
    """
        Avalia o desempenho do modelo com métricas corrigidas e robustas
    """
    def evaluate_model(self, test_df: pd.DataFrame, 
                      user_factors: np.ndarray, 
                      item_factors: np.ndarray, 
                      user_to_idx: Dict, 
                      item_to_idx: Dict,
                      train_matrix: np.ndarray = None,
                      model_type: str = None) -> Dict:
        path_log    =   self.cfg.path_log

        message =   f"Avaliando modelo {model_type or 'desconhecido'}..."
        log_and_print(path_log, message, "normal")
        
        n_users =   len(user_to_idx)
        n_items =   len(item_to_idx)
        
        #   Criar matriz de teste
        test_matrix         =   np.zeros((n_users, n_items))
        test_interactions   =   0
        
        for _, row in test_df.iterrows():
            user_idx    =   user_to_idx.get(row['user'])
            item_idx    =   item_to_idx.get(row['item'])
            if user_idx is not None and item_idx is not None:
                test_matrix[user_idx, item_idx] =   1
                test_interactions += 1
        
        message =   f"Interações de teste válidas: {test_interactions}"
        log_and_print(path_log, message, "normal")
        
        if test_interactions == 0:
            message =   "Nenhuma interação de teste válida encontrada!"
            log_and_print(path_log, message, "error")
            return self._create_default_metrics()
        
        metrics =   {}
        top_k   =   self.cfg.evaluation_top_k
        
        #   Verificar dimensões dos fatores
        if user_factors.shape[0] != n_users or item_factors.shape[0] != n_items:
            message =   (
                f"Dimensões inconsistentes\n"
                f" - Utilizadores: {user_factors.shape[0]} vs {n_users},\n"
                f" - Itens: {item_factors.shape[0]} vs {n_items}"
            )
            log_and_print(path_log, message, "error")
        
        #   Calcular predições
        try:
            predictions =   self._compute_predictions(user_factors, item_factors, model_type)
            if predictions is None:
                return self._create_default_metrics()
                
        except Exception as e:
            message =   f"Erro no cálculo de predições: {str(e)}"
            log_and_print(path_log, message, "error")
            return self._create_default_metrics()
        
        #   Obter top-k itens para cada utilizador
        top_items   =   self._get_top_k_items(predictions, top_k, train_matrix)
        
        #   Calcular métricas básicas
        precision, recall, ndcg, hit_ratio  =   self._calculate_basic_metrics(
            test_matrix, predictions, top_items, top_k
        )
        
        metrics.update({
            'precision@k': precision,
            'recall@k': recall,  
            'ndcg@k': ndcg,
            'hit_ratio@k': hit_ratio
        })
        
        #   Métricas adicionais se dados de treino disponíveis
        if train_matrix is not None:
            coverage    =   self._calculate_coverage(top_items, n_items)
            diversity   =   self._calculate_diversity_robust(top_items, item_factors, model_type)
            novelty     =   self._calculate_novelty(top_items, train_matrix)
            serendipity =   self._calculate_serendipity(top_items, train_matrix, predictions)
            
            #   Métricas adicionais
            map_score   =   self._calculate_map(test_matrix, predictions, top_k)
            mrr_score   =   self._calculate_mrr(test_matrix, predictions)
            
            metrics.update({
                'coverage@k': coverage,
                'diversity@k': diversity,
                'novelty@k': novelty,
                'serendipity@k': serendipity,
                'map@k': map_score,
                'mrr': mrr_score
            })
        
        # Validar métricas
        metrics = self._validate_metrics(metrics)
        
        message =   f"Avaliação concluída para {model_type or 'modelo'}:"
        log_and_print(path_log, message, "success")
        for metric, value in metrics.items():
            message =   f"  {metric}: {value:.4f}"
            log_and_print(path_log, message, "info")
        
        return metrics

    """
        Cria métricas padrão quando a avaliação falha
    """
    def _create_default_metrics(self) -> Dict:
        return {
            'precision@k': 0.0,
            'recall@k': 0.0,
            'ndcg@k': 0.0,
            'hit_ratio@k': 0.0,
            'coverage@k': 0.0,
            'diversity@k': 0.5,
            'novelty@k': 0.5,
            'serendipity@k': 0.5,
            'map@k': 0.0,
            'mrr': 0.0
        }
    
    """
        Computa predições de forma robusta
    """
    def _compute_predictions(self, user_factors: np.ndarray, item_factors: np.ndarray, model_type: str = None) -> np.ndarray:
        path_log    =   self.cfg.path_log
        try:
            #   Verificar se as dimensões são compatíveis
            if user_factors.shape[1] != item_factors.shape[1]:
                message =   f"Ajustando dimensões dos fatores: {user_factors.shape[1]} vs {item_factors.shape[1]}"
                log_and_print(path_log, message, "normal")
                
                min_dim         =   min(user_factors.shape[1], item_factors.shape[1])
                user_factors    =   user_factors[:, :min_dim]
                item_factors    =   item_factors[:, :min_dim]
            
            #   Verificar valores inválidos
            if np.any(np.isnan(user_factors)) or np.any(np.isinf(user_factors)):
                message =   "Valores inválidos nos fatores de utilizadores"
                log_and_print(path_log, message, "warning")
                user_factors    =   np.nan_to_num(user_factors, 0)
            
            if np.any(np.isnan(item_factors)) or np.any(np.isinf(item_factors)):
                message =   "Valores inválidos nos fatores de itens"
                log_and_print(path_log, message, "warning")
                item_factors    =   np.nan_to_num(item_factors, 0)
            
            #   Calcular predições
            predictions =   user_factors @ item_factors.T
            
            #   Verificar resultado
            if np.any(np.isnan(predictions)) or np.any(np.isinf(predictions)):
                message =   "Valores inválidos nas predições"
                log_and_print(path_log, message, "warning")
                predictions =   np.nan_to_num(predictions, 0)
            
            #   Adicionar ruído pequeno para quebrar empates
            noise_scale =   np.std(predictions) * 1e-6
            if noise_scale > 0:
                predictions += np.random.normal(0, noise_scale, predictions.shape)
            
            return predictions
            
        except Exception as e:
            message =   f"Erro no cálculo de predições: {str(e)}"
            log_and_print(path_log, message, "error")
            return None

    """
        Obtém top-k itens para cada utilizador, excluindo itens já vistos
    """
    def _get_top_k_items(self, predictions: np.ndarray, top_k: int, train_matrix: np.ndarray = None) -> np.ndarray:
        n_users, n_items    =   predictions.shape
        top_items   =   np.zeros((n_users, top_k), dtype=int)
        
        for u in range(n_users):
            user_scores =   predictions[u].copy()
            
            #   Remover itens já vistos no treino
            if train_matrix is not None:
                user_scores[train_matrix[u] > 0] = -np.inf
            
            #   Obter top-k
            try:
                top_indices =   np.argsort(user_scores)[-top_k:][::-1]
                
                #   Verificar se temos itens suficientes
                valid_items =   top_indices[user_scores[top_indices] > -np.inf]
                
                if len(valid_items) >= top_k:
                    top_items[u]    =   top_indices
                else:
                    #   Preencher com itens válidos + itens aleatórios
                    remaining   =   top_k - len(valid_items)
                    all_items   =   np.arange(n_items)
                    if train_matrix is not None:
                        unseen_items    =   all_items[train_matrix[u] == 0]
                        if len(unseen_items) >= remaining:
                            random_items    =   np.random.choice(unseen_items, remaining, replace=False)
                        else:
                            random_items    =   np.random.choice(all_items, remaining, replace=False)
                    else:
                        random_items    =   np.random.choice(all_items, remaining, replace=False)
                    
                    combined        =   np.concatenate([valid_items, random_items])
                    top_items[u]    =   combined[:top_k]
                    
            except Exception as e:
                message =   f"Erro ao obter top-k para utilizador {u}: {str(e)}"
                log_and_print(self.cfg.path_log, message, "error")
                
                #   Fallback: itens aleatórios
                top_items[u]    =   np.random.choice(n_items, top_k, replace=False)
        
        return top_items

    """
        Calcula métricas básicas
    """
    def _calculate_basic_metrics(self, test_matrix: np.ndarray, 
                               predictions: np.ndarray, 
                               top_k_items: np.ndarray,
                               top_k: int) -> tuple:
        
        n_users =   test_matrix.shape[0]
        precisions, recalls, ndcgs  =   [], [], []
        hit_count   =   0
        
        for user_idx in range(n_users):
            actual_items    =   np.where(test_matrix[user_idx] > 0)[0]
            
            if len(actual_items) == 0:
                #   Pular utilizadores sem interações de teste
                continue  
                
            predicted_items =   top_k_items[user_idx]
            hits        =   np.isin(predicted_items, actual_items)
            num_hits    =   np.sum(hits)
            
            #   Precision@K
            precision   =   num_hits / top_k if top_k > 0 else 0
            precisions.append(precision)
            
            #   Recall@K  
            recall  =   num_hits / len(actual_items) if len(actual_items) > 0 else 0
            recalls.append(recall)
            
            #   Hit Ratio
            if num_hits > 0:
                hit_count += 1
            
            #   NDCG@K
            dcg =   0
            for i, item in enumerate(predicted_items):
                if item in actual_items:
                    #   i+2 porque log2(1)=0
                    dcg += 1 / np.log2(i + 2)  
            
            #   IDCG (ideal DCG)
            idcg    =   0
            ideal_length    =   min(top_k, len(actual_items))
            for i in range(ideal_length):
                idcg += 1 / np.log2(i + 2)
            
            ndcg    =   dcg / idcg if idcg > 0 else 0
            ndcgs.append(ndcg)
        
        #   Médias das métricas
        avg_precision   =   np.mean(precisions) if precisions else 0
        avg_recall      =   np.mean(recalls) if recalls else 0  
        avg_ndcg        =   np.mean(ndcgs) if ndcgs else 0
        hit_ratio       =   hit_count / max(1, len([u for u in range(n_users) 
                                          if np.sum(test_matrix[u]) > 0]))
        
        return avg_precision, avg_recall, avg_ndcg, hit_ratio

    """
        Calcula cobertura do catálogo
    """
    def _calculate_coverage(self, top_k_items: np.ndarray, n_items: int) -> float:
        unique_items    =   np.unique(top_k_items)
        return len(unique_items) / n_items

    """
        Calcula diversidade com tratamento para diferentes modelos
    """
    def _calculate_diversity_robust(self, top_k_items: np.ndarray, 
                                  item_factors: np.ndarray, 
                                  model_type: str = None) -> float:
        diversities =   []
        
        #   Para CDAE, usar estratégia diferente
        if model_type   ==  'CDAE':
            return self._calculate_diversity_cdae(top_k_items)
        
        for user_items in top_k_items:
            if len(user_items) <= 1:
                #   Máxima diversidade para 1 item
                diversities.append(1.0)  
                continue
                
            try:
                #   Usar apenas itens válidos
                valid_items =   user_items[user_items < len(item_factors)]
                if len(valid_items) <= 1:
                    diversities.append(1.0)
                    continue
                
                item_embeddings =   item_factors[valid_items]
                
                #   Verificar valores inválidos
                if np.any(np.isnan(item_embeddings)) or np.any(np.isinf(item_embeddings)):
                    diversities.append(0.5)  #  Valor neutro
                    continue
                
                #   Normalizar embeddings
                norms   =   np.linalg.norm(item_embeddings, axis=1, keepdims=True)
                norms[norms == 0]   =   1
                item_embeddings_norm    =   item_embeddings / norms
                
                #   Calcular similaridade
                similarity_matrix   =   np.dot(item_embeddings_norm, item_embeddings_norm.T)
                np.fill_diagonal(similarity_matrix, 0)
                
                # Diversidade   =   1 - similaridade média
                avg_similarity  =   np.mean(similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)])
                diversity   =   1 - max(0, min(1, avg_similarity))
                diversities.append(diversity)
                
            except Exception as e:
                message =   f"Erro no cálculo de diversidade: {str(e)}"
                log_and_print(self.cfg.path_log, message, "error")
                diversities.append(0.5)  # Valor neutro
        
        return np.mean(diversities) if diversities else 0.5
    
    """
        Calcula diversidade específica para CDAE usando IDs dos itens
    """
    def _calculate_diversity_cdae(self, top_k_items: np.ndarray) -> float:
        
        diversities = []
        
        for user_items in top_k_items:
            if len(user_items) <= 1:
                diversities.append(1.0)
                continue
            
            #   Para CDAE, usar diversidade baseada na variação dos IDs
            unique_items    = len(np.unique(user_items))
            max_diversity   = min(len(user_items), unique_items)
            diversity = unique_items / len(user_items)
            diversities.append(diversity)
        
        return np.mean(diversities) if diversities else 1.0

    """
        Calcula novidade dos itens recomendados
    """
    def _calculate_novelty(self, top_k_items: np.ndarray, train_matrix: np.ndarray) -> float:
        item_popularity = np.sum(train_matrix > 0, axis=0)
        max_popularity  = np.max(item_popularity) if len(item_popularity) > 0 else 1
        
        if max_popularity == 0:
            return 1.0  # Todos os itens são igualmente "novos"
        
        novelties = []
        
        for user_items in top_k_items:
            valid_items = user_items[user_items < len(item_popularity)]
            if len(valid_items) == 0:
                novelties.append(1.0)
                continue
                
            popularity_scores = item_popularity[valid_items] / max_popularity
            novelty = np.mean(1 - popularity_scores)
            novelties.append(max(0, min(1, novelty)))
        
        return np.mean(novelties) if novelties else 1.0
    
    """
        Calcula serendipidade das recomendações
    """
    def _calculate_serendipity(self, top_k_items: np.ndarray, train_matrix: np.ndarray,
                             predictions: np.ndarray) -> float:
        
        item_popularity = np.sum(train_matrix > 0, axis=0)
        max_popularity = np.max(item_popularity) if len(item_popularity) > 0 else 1
        
        if max_popularity == 0:
            return 1.0  # Todos os itens são igualmente "serendipitous"
        
        serendipities = []
        
        for u, user_items in enumerate(top_k_items):
            valid_items = user_items[user_items < len(item_popularity)]
            if len(valid_items) == 0:
                serendipities.append(1.0)
                continue
            
            # Serendipidade = surpresa (baixa popularidade) * relevância (score alto)
            popularity_scores = item_popularity[valid_items] / max_popularity
            surprise = 1 - popularity_scores
            
            # Obter scores de relevância se disponível
            if u < len(predictions) and len(valid_items) > 0:
                max_items = min(len(valid_items), predictions.shape[1])
                relevance_scores = predictions[u, valid_items[:max_items]]
                if len(relevance_scores) > 0:
                    relevance_scores = (relevance_scores - np.min(relevance_scores))
                    if np.max(relevance_scores) > 0:
                        relevance_scores = relevance_scores / np.max(relevance_scores)
                    else:
                        relevance_scores = np.ones_like(relevance_scores) * 0.5
                else:
                    relevance_scores = np.ones(len(valid_items)) * 0.5
            else:
                relevance_scores = np.ones(len(valid_items)) * 0.5
            
            # Combinar surpresa e relevância
            serendipity = np.mean(surprise * relevance_scores)
            serendipities.append(max(0, min(1, serendipity)))
        
        return np.mean(serendipities) if serendipities else 1.0

    """
        Calcula Mean Average Precision
    """
    def _calculate_map(self, test_matrix: np.ndarray, predictions: np.ndarray, k: int) -> float:
        map_scores = []
        n_users = test_matrix.shape[0]
        
        for u in range(n_users):
            actual_items = np.where(test_matrix[u] > 0)[0]
            if len(actual_items) == 0:
                continue
                
            user_scores = predictions[u]
            sorted_indices = np.argsort(user_scores)[::-1][:k]
            
            precisions_at_k = []
            hits = 0
            
            for i, item in enumerate(sorted_indices):
                if item in actual_items:
                    hits += 1
                    precisions_at_k.append(hits / (i + 1))
            
            if precisions_at_k:
                map_scores.append(np.mean(precisions_at_k))
        
        return np.mean(map_scores) if map_scores else 0

    """
        Calcula Mean Reciprocal Rank
    """
    def _calculate_mrr(self, test_matrix: np.ndarray, predictions: np.ndarray) -> float:
        
        reciprocal_ranks = []
        n_users = test_matrix.shape[0]
        
        for u in range(n_users):
            actual_items = np.where(test_matrix[u] > 0)[0]
            if len(actual_items) == 0:
                continue
                
            user_scores = predictions[u]
            sorted_indices = np.argsort(user_scores)[::-1]
            
            for rank, item in enumerate(sorted_indices, 1):
                if item in actual_items:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)
        
        return np.mean(reciprocal_ranks) if reciprocal_ranks else 0

    """
        Valida e corrige métricas inválidas
    """
    def _validate_metrics(self, metrics: Dict) -> Dict:
        path_log    =   self.cfg.path_log    
        validated = {}
        
        for metric, value in metrics.items():
            if np.isnan(value) or np.isinf(value):
                message =   f"Métrica {metric} inválida ({value}), definindo como 0"
                log_and_print(path_log, message, "warning")
                validated[metric] = 0.0
            elif value < 0:
                message =   f"Métrica {metric} negativa ({value}), definindo como 0"
                log_and_print(path_log, message, "warning")
                validated[metric] = 0.0
            elif value > 1 and metric != 'mrr':  # MRR pode ser > 1 teoricamente
                if metric in ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 
                             'coverage@k', 'diversity@k', 'novelty@k', 'serendipity@k']:
                    
                    message =   f"Métrica {metric} > 1 ({value}), limitando a 1"
                    log_and_print(path_log, message, "warning")
                    validated[metric] = 1.0
                else:
                    validated[metric] = float(value)
            else:
                validated[metric] = float(value)
        
        return validated

    """
        Guarda os resultados da avaliação
    """
    def save_results(self, results: Dict, results_path: str = None) -> None:
        
        if results_path is None:
            results_path = self.cfg.path_06_collaborative_models_results_json_file
        
        # Criar diretório se necessário
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        log_and_print(self.cfg.path_log, f"Resultados da avaliação guardados em {results_path}", "info")


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    evaluator   =   Evaluator(cfg)

    #   Carregar test
    test_df =   pd.read_csv(cfg.path_06_collaborative_test_csv_file)

    #   Carregar mapeamentos
    with open(cfg.path_06_collaborative_user_mapping, 'rb') as f:
        user_to_idx =   pickle.load(f)
    with open(cfg.path_06_collaborative_item_mapping, 'rb') as f:
        item_to_idx =   pickle.load(f)

    #   Tentar carregar modelo BPR como exemplo
    # bpr_model_path  =   cfg.dir_06_collaborative_model.replace('.npz', '_bpr.npz')
    bpr_model_path  =   cfg.path_06_collaborative_model_bpr
    if os.path.exists(bpr_model_path):
        model_data      =   np.load(bpr_model_path)
        user_factors    =   model_data['user_factors']
        item_factors    =   model_data['item_factors']

        #   Carregar matriz de treino
        train_df    = pd.read_csv(cfg.path_06_collaborative_train_csv_file)
        
        n_users =   len(user_to_idx)
        n_items =   len(item_to_idx)
        
        train_matrix    =   np.zeros((n_users, n_items))

        for _, row in train_df.iterrows():
            train_matrix[row['user_idx'], row['item_idx']] = row['rating']
         
        #   Avaliar modelo
        results =   evaluator.evaluate_model(
            test_df, user_factors, item_factors, 
            user_to_idx, item_to_idx, train_matrix, 
            model_type='BPR'
        )

        evaluator.save_results(results)
        log_and_print(path_log, "Avaliação de exemplo concluída.", "success")
    else:
        log_and_print(path_log, "Modelo BPR não encontrado para teste.", "error")






if __name__ == "__main__":
    main()