import numpy as np
import pandas as pd
import configparser
import pickle
from typing import Dict, List
import os
from sklearn.metrics.pairwise import cosine_similarity
import json


from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print


class EnsembleRecommender:
    """
        Inicializa o recomendador ensemble
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        #   Carregar mapeamentos
        with open(self.cfg.path_06_collaborative_user_mapping, 'rb') as f:
            self.user_to_idx = pickle.load(f)
        with open(self.cfg.path_06_collaborative_item_mapping, 'rb') as f:
            self.item_to_idx = pickle.load(f)

        self.n_users = len(self.user_to_idx)
        self.n_items = len(self.item_to_idx)
        
        self.models = {}
        self.load_models()

        #   Carregando treino
        train_df = pd.read_csv(self.cfg.path_06_collaborative_train_csv_file)
        self.train_matrix = np.zeros((self.n_users, self.n_items))

        for _, row in train_df.iterrows():
            self.train_matrix[row['user_idx'], row['item_idx']] = row['rating']
        
        #   Carregando dados processados
        processed_df = pd.read_csv(self.cfg.path_06_collaborative_processed_data_csv_file)
        
        self.item_info = processed_df[['item', 'item_name']].drop_duplicates().set_index('item').to_dict()['item_name']
        self.idx_to_item = {v: k for k, v in self.item_to_idx.items()}
        
        # Carregar resultados de avaliação para balanceamento inteligente
        self.load_evaluation_results()

    """
        Carrega todos os modelos treinados
    """
    def load_models(self):
        path_log    =   self.cfg.path_log
        try:
            from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel

            bpr_model = BPRModel(self.cfg)
            bpr_model.n_users = self.n_users
            bpr_model.n_items = self.n_items
            bpr_model.load_model(self.cfg.path_06_collaborative_model_bpr)
            self.models['BPR'] = bpr_model

        except Exception as e:
            message =   f"Não foi possível carregar o modelo BPR: {str(e)}"
            log_and_print(path_log, message, "error")
            
        try:
            from utils.u6_collaborative.utils_6_3_model_wmf import WMFModel

            wmf_model = WMFModel(self.cfg)
            wmf_model.n_users = self.n_users
            wmf_model.n_items = self.n_items
            wmf_model.load_model(self.cfg.path_06_collaborative_model_wmf)
            self.models['WMF'] = wmf_model

        except Exception as e:
            message =   f"Não foi possível carregar o modelo WMF: {str(e)}"
            log_and_print(path_log, message, "error")
            
        try:
            from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel

            cdae_model = CDAEModel(self.cfg)
            cdae_model.n_users = self.n_users
            cdae_model.n_items = self.n_items
            cdae_model.load_model(self.cfg.path_06_collaborative_model_cdae)
            self.models['CDAE'] = cdae_model

        except Exception as e:
            message =   f"Não foi possível carregar o modelo CDAE: {str(e)}"
            log_and_print(path_log, message, "error")

    """
        Carrega resultados de avaliação para balanceamento inteligente
    """
    def load_evaluation_results(self):
        self.model_scores = {}
        try:
            comparison_path = self.cfg.path_06_collaborative_models_comparison_json_file

            if os.path.exists(comparison_path):
                with open(comparison_path, 'r') as f:
                    comparison_results = json.load(f)
                
                for model_name in ['BPR', 'WMF', 'CDAE']:
                    if model_name in comparison_results and 'precision@k' in comparison_results[model_name]:
                        self.model_scores[model_name] = comparison_results[model_name]['precision@k']
                    else:
                        self.model_scores[model_name] = 0.01  # Valor padrão baixo
            else:
                # Valores padrão se não houver resultados
                self.model_scores = {'BPR': 0.4, 'WMF': 0.3, 'CDAE': 0.3}
                
        except Exception as e:
            message =   f"Erro ao carregar resultados de avaliação: {str(e)}"
            log_and_print(self.cfg.path_log, message, "error")
            self.model_scores = {'BPR': 0.4, 'WMF': 0.3, 'CDAE': 0.3}

    """
        Combina recomendações dos modelos usando pesos
    """
    def recommend_ensemble(self, user_id: str, top_k: int = 10, 
                          weights: Dict[str, float] = None,
                          diversify: bool = True) -> List[Dict]:
        
        if weights is None:
            weights = self.calculate_adaptive_weights()
        
        user_idx = self.user_to_idx[user_id]
        all_scores = np.zeros(self.n_items)
        
        for model_name, model in self.models.items():
            if model_name in weights and weights[model_name] > 0:
                try:
                    if model_name == 'CDAE':
                        indices, scores = model.predict_batch(np.array([user_idx]), top_k=self.n_items)
                        scores = scores[0]
                    else:
                        _, scores = model.predict(user_idx, top_k=self.n_items)
                    
                    # Normalizar scores para [0, 1]
                    if np.max(scores) > np.min(scores):
                        scores = (scores - np.min(scores)) / (np.max(scores) - np.min(scores))
                    else:
                        scores = np.ones_like(scores) * 0.5
                    
                    all_scores += weights[model_name] * scores
                except Exception as e:
                    message =   f"Erro ao obter previsões do modelo {model_name}: {str(e)}"
                    log_and_print(self.cfg.path_log, message, "error")
        
        # Definir scores de itens já interagidos como -infinito
        all_scores[self.train_matrix[user_idx] > 0] = -np.inf
        
        if diversify:
            top_indices = self.diversify_recommendations(all_scores, user_idx, top_k)
        else:
            top_indices = np.argsort(all_scores)[-top_k:][::-1]
        
        recommendations = []
        for idx in top_indices:
            item_id = self.idx_to_item[idx]
            recommendations.append({
                'item_id': item_id,
                'item_name': self.item_info.get(item_id, 'Desconhecido'),
                'score': float(all_scores[idx])
            })
        
        return recommendations

    """
        Calcula pesos adaptativos baseados no desempenho dos modelos
    """
    def calculate_adaptive_weights(self):
        
        total_score = sum(self.model_scores.values())
        if total_score > 0:
            weights = {model: score/total_score for model, score in self.model_scores.items()}
        else:
            weights = {'BPR': 0.4, 'WMF': 0.3, 'CDAE': 0.3}
        
        message =   f"Pesos adaptativos do ensemble: {weights}"
        log_and_print(self.cfg.path_log, message, "info")
        return weights

    """
        Diversifica recomendações usando MMR
    """
    def diversify_recommendations(self, scores: np.ndarray, user_idx: int, top_k: int = 10, 
                                diversity_factor: float = 0.5) -> np.ndarray:
        
        if not all(hasattr(model, 'item_factors') for model in self.models.values()):
            return np.argsort(scores)[-top_k:][::-1]
        
        # Usar fatores do primeiro modelo disponível
        model = next(iter(self.models.values()))
        item_similarity = cosine_similarity(model.item_factors)
        
        selected = []
        candidates = list(range(len(scores)))
        
        interacted_items = np.where(self.train_matrix[user_idx] > 0)[0]
        candidates = [c for c in candidates if c not in interacted_items and scores[c] > -np.inf]
        
        for _ in range(min(top_k, len(candidates))):
            mmr_scores = []
            for candidate in candidates:
                if not selected:
                    relevance = scores[candidate]
                    diversity = 1
                else:
                    relevance = scores[candidate]
                    max_similarity = max([item_similarity[candidate][s] for s in selected]) if selected else 0
                    diversity = 1 - max_similarity
                
                mmr_score = diversity_factor * relevance + (1 - diversity_factor) * diversity
                mmr_scores.append(mmr_score)
            
            best_idx = candidates[np.argmax(mmr_scores)]
            selected.append(best_idx)
            candidates.remove(best_idx)
        
        return np.array(selected)

    """
        Gera recomendações ensemble para todos os utilizadores
    """
    def recommend_for_all_users(self, top_k: int = 10) -> Dict:
        all_recommendations = {}
        for user_id in self.user_to_idx.keys():
            try:
                all_recommendations[str(user_id)] = self.recommend_ensemble(user_id, top_k)
            except Exception as e:
                log_and_print(self.cfg.path_log, f"Erro ao gerar recomendações para o utilizador {user_id}: {str(e)}", "error")
                continue
        
        output_path = os.path.join(self.cfg.dir_06_collaborative_ensemble, 'recommendations.json')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_recommendations, f, indent=4)
        
        return all_recommendations


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    ensemble = EnsembleRecommender(cfg)

    user_id = list(ensemble.user_to_idx.keys())[0]
    recommendations = ensemble.recommend_ensemble(user_id)

    message =   f"Recomendações ensemble para o utilizador {user_id}:"
    log_and_print(path_log, message, "normal")
    for i, rec in enumerate(recommendations, 1):
        message =   f"{i}. {rec['item_name']} (Score: {rec['score']:.4f})"
        log_and_print(path_log, message, "normal")

    message =   "\nA gerar recomendações para todos os utilizadores..."
    log_and_print(path_log, message, "normal")
    
    all_recommendations = ensemble.recommend_for_all_users()
    
    message =   f"Recomendações ensemble geradas para {len(all_recommendations)} utilizadores."
    log_and_print(path_log, message, "info")



if __name__ == "__main__":
    main()