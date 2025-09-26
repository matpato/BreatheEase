import pandas as pd
import numpy as np
import pickle
import configparser
import json
from typing import Dict, List
import os
import sys
from sklearn.metrics.pairwise import cosine_similarity

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print

class Recommender:
    """
        Inicializa o recomendador com otimizações de performance
    """
    def __init__(self, config: MyConfiguration, model_type: str = 'BPR'):
        self.cfg = config
        self.model_type = model_type

        #   Carregar mapeamentos
        with open(self.cfg.path_06_collaborative_user_mapping, 'rb') as f:
            self.user_to_idx = pickle.load(f)
        with open(self.cfg.path_06_collaborative_item_mapping, 'rb') as f:
            self.item_to_idx = pickle.load(f)

        self.n_users = len(self.user_to_idx)
        self.n_items = len(self.item_to_idx)

        self.idx_to_user = {v: k for k, v in self.user_to_idx.items()}
        self.idx_to_item = {v: k for k, v in self.item_to_idx.items()}
        
        self.load_model()

        processed_df = pd.read_csv(self.cfg.path_06_collaborative_processed_data_csv_file)
        self.item_info = processed_df[['item', 'item_name']].drop_duplicates().set_index('item').to_dict()['item_name']
        
        train_df = pd.read_csv(self.cfg.path_06_collaborative_train_csv_file)
        self.train_matrix = np.zeros((self.n_users, self.n_items))
        for _, row in train_df.iterrows():
            user_idx = row['user_idx']
            item_idx = row['item_idx']
            self.train_matrix[user_idx, item_idx] = row['rating']

    """
        Carrega o modelo treinado
    """
    def load_model(self):
        path_log    =   self.cfg.path_log
        try:
            if self.model_type == 'BPR':
                from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel
                
                model_path = self.cfg.path_06_collaborative_model_bpr
                self.model = BPRModel(self.cfg)
                self.model.n_users = self.n_users
                self.model.n_items = self.n_items
                self.model.load_model(model_path)

            elif self.model_type == 'WMF':
                from utils.u6_collaborative.utils_6_3_model_wmf import WMFModel

                model_path = self.cfg.path_06_collaborative_model_wmf
                self.model = WMFModel(self.cfg)
                self.model.n_users = self.n_users
                self.model.n_items = self.n_items
                self.model.load_model(model_path)

            elif self.model_type == 'CDAE':
                from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel

                model_path = self.cfg.path_06_collaborative_model_cdae
                self.model = CDAEModel(self.cfg)
                self.model.n_users = self.n_users
                self.model.n_items = self.n_items
                self.model.load_model(model_path)
            else:
                message =   f"Tipo de modelo desconhecido: {self.model_type}"
                log_and_print(path_log, message, "error")
                raise ValueError(message)
        except Exception as e:
            message =   f"Erro ao carregar o modelo {self.model_type}: {str(e)}"
            log_and_print(path_log, message, "error")
            raise ValueError(message)

    """
        Gera recomendações para todos os utilizadores usando processamento em batch
    """
    def recommend_for_all_users(self):
        top_k = self.cfg.recommendation_top_k
        batch_size = self.cfg.recommendation_batch_size
        
        all_recommendations = {}
        user_ids = list(self.user_to_idx.keys())
        user_indices = np.array([self.user_to_idx[user_id] for user_id in user_ids])
        
        # Processar em batches
        for start in range(0, len(user_indices), batch_size):
            end = min(start + batch_size, len(user_indices))
            batch_indices = user_indices[start:end]
            
            message = f"Processando batch {start//batch_size + 1}/{(len(user_indices)-1)//batch_size + 1}"
            log_and_print(self.cfg.path_log, message, "normal")
            
            batch_recommendations = self.recommend_for_user_batch(batch_indices, top_k)
            
            for i, user_idx in enumerate(batch_indices):
                user_id = self.idx_to_user[user_idx]
                all_recommendations[str(user_id)] = batch_recommendations[i]
        
        # Guardar em ficheiro
        
        output_path = os.path.join(self.cfg.dir_06_collaborative_model, self.model_type, 'recommendations.json')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_recommendations, f, indent=4)
        
        return all_recommendations

    """
        Gera recomendações para um batch de utilizadores
    """
    def recommend_for_user_batch(self, user_indices: np.ndarray, top_k: int = None):
        
        if top_k is None:
            top_k = int(self.cfg.recommendation_top_k)
        
        # Obter scores em batch
        batch_scores = self.predict_batch(user_indices, top_k=self.n_items)
        
        # Processar cada utilizador no batch
        all_recommendations = []
        for i, user_idx in enumerate(user_indices):
            scores = batch_scores[i]
            
            # Definir scores de itens já interagidos como -infinito
            scores[self.train_matrix[user_idx] > 0] = -np.inf
            
            # Aplicar diversificação se activado
            diversify = self.cfg.diversify
            if diversify:
                top_indices = self.diversify_recommendations(scores, user_idx, top_k)
            else:
                top_indices = np.argsort(scores)[-top_k:][::-1]
            
            recommendations = []
            for idx in top_indices:
                item_id = self.idx_to_item[idx]
                recommendations.append({
                    'item_id': item_id,
                    'item_name': self.item_info.get(item_id, 'Desconhecido'),
                    'score': float(scores[idx])
                })
            
            all_recommendations.append(recommendations)
        
        return all_recommendations

    """
        Previsão em batch para melhor performance
    """
    def predict_batch(self, user_indices: np.ndarray, top_k: int = None):
        if top_k is None:
            top_k = int(self.cfg.recommendation_top_k)
        
        if self.model_type == 'BPR':
            # Calcular todos os scores de uma vez
            scores = self.model.user_factors[user_indices] @ self.model.item_factors.T
            return scores
        elif self.model_type == 'WMF':
            # Calcular todos os scores de uma vez
            scores = self.model.user_factors[user_indices] @ self.model.item_factors.T
            return scores
        elif self.model_type == 'CDAE':
            # Usar a função de batch do CDAE
            indices, scores = self.model.predict_batch(user_indices, top_k=self.n_items)
            return scores
        else:
            message = f"Tipo de modelo não suportado: {self.model_type}"
            log_and_print(self.cfg.path_log, message, "error")
            raise ValueError(message)
    
    """
        Diversifica recomendações usando MMR
    """
    def diversify_recommendations(self, scores: np.ndarray, user_idx: int, top_k: int = 10):
        
        if not hasattr(self.model, 'item_factors'):
            return np.argsort(scores)[-top_k:][::-1]
        
        diversity_factor = self.cfg.diversity_factor
        item_similarity = cosine_similarity(self.model.item_factors)
        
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
        Gera recomendações para uma amostra de utilizadores
    """
    def sample_recommendations(self, num_users: int = None):
        
        if num_users is None:
            num_users = int(self.cfg.sample_users)
        
        user_ids = list(self.user_to_idx.keys())[:num_users]
        sample_recommendations = {}
        
        for user_id in user_ids:
            user_idx = self.user_to_idx[user_id]
            recommendations = self.recommend_for_user_batch(np.array([user_idx]))[0]
            sample_recommendations[str(user_id)] = recommendations
        
        return sample_recommendations


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log
    
    # Ler argumentos
    if len(sys.argv) > 1:
        model_type = sys.argv[1].upper()
        if model_type not in ['BPR', 'WMF', 'CDAE']:
            message =   f"Tipo de modelo inválido: {model_type}. Usando BPR como padrão."
            log_and_print(path_log, message, "error")
            model_type = 'BPR'
    else:
        model_type = 'BPR'

    recommender = Recommender(config=cfg, model_type=model_type)

    message =   f"A gerar recomendações para todos os utilizadores com modelo {model_type}..."
    log_and_print(path_log, message, "normal")
    all_recommendations = recommender.recommend_for_all_users()
    message =   f"Recomendações geradas para {len(all_recommendations)} utilizadores."
    log_and_print(path_log, message, "info")

    # Gerar recomendações para pequena amostra de utilizadores
    sample_recs = recommender.sample_recommendations(3)

    message =   f"\nRecomendações de amostra para modelo {model_type}:"
    log_and_print(path_log, message, "normal")
    for user_id, recs in sample_recs.items():
        log_and_print(path_log, f"\nUtilizador: {user_id}", "normal")
        for i, rec in enumerate(recs, 1):
            message =   f"{i}. {rec['item_name']} (Score: {rec['score']:.4f})"
            log_and_print(path_log, message, "normal")


if __name__ == "__main__":
    main()