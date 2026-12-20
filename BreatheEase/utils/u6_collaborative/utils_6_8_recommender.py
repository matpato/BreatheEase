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
from typing import Dict, List
import os
import sys

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    load_mappings, load_train_matrix, get_cold_items_mask, get_model_path, get_model_dir,
    build_item_embeddings, cosine_similarity_matrix, get_seed, mmr_select, top_k_indices, save_json
)

SUPPORTED_MODELS    =   ['BPR', 'WMF', 'CDAE', 'MostPop', 'Random', 'ItemKNN']


class Recommender:
    """
        Gera as recomendações de entidades de UM modelo (BPR, WMF, CDAE, MostPop, Random, ItemKNN).
    """
    def __init__(self, config: MyConfiguration, model_type: str = 'BPR'):
        self.cfg        =   config
        self.model_type =   model_type

        self.user_to_idx, self.item_to_idx  =   load_mappings(self.cfg)
        self.n_users    =   len(self.user_to_idx)
        self.n_items    =   len(self.item_to_idx)

        self.idx_to_user    =   {v: k for k, v in self.user_to_idx.items()}
        self.idx_to_item    =   {v: k for k, v in self.item_to_idx.items()}

        self.train_matrix   =   load_train_matrix(self.cfg, self.n_users, self.n_items)

        #   Itens com poucas (ou zero) interações no TREINO não têm sinal para o modelo
        min_item_interactions   =   getattr(self.cfg, 'min_item_interactions', 1)
        self.cold_items_mask    =   get_cold_items_mask(self.train_matrix, min_item_interactions)
        n_cold  =   int(self.cold_items_mask.sum())
        if n_cold > 0:
            log_and_print(
                self.cfg.path_log,
                f"{n_cold} itens com menos de {min_item_interactions} interações em treino serão excluídos das recomendações",
                "warning"
            )

        self._item_similarity   =   None
        self.load_model()

        processed_df    =   pd.read_csv(self.cfg.path_06_collaborative_processed_data_csv_file)
        self.item_info  =   processed_df[['item', 'item_name']].drop_duplicates('item').set_index('item')['item_name'].to_dict()

    """
        Carrega o modelo treinado
    """
    def load_model(self):
        path_log    =   self.cfg.path_log
        try:
            if self.model_type == 'BPR':
                from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel
                self.model  =   BPRModel(self.cfg)
            elif self.model_type == 'WMF':
                from utils.u6_collaborative.utils_6_3_model_wmf import WMFModel
                self.model  =   WMFModel(self.cfg)
            elif self.model_type == 'CDAE':
                from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel
                self.model  =   CDAEModel(self.cfg)
            elif self.model_type == 'MostPop':
                from utils.u6_collaborative.utils_6_5_item_popularity import MostPopModel
                self.model  =   MostPopModel(self.cfg)
            elif self.model_type == 'Random':
                from utils.u6_collaborative.utils_6_13_baselines import RandomModel
                self.model  =   RandomModel(self.cfg)
            elif self.model_type == 'ItemKNN':
                from utils.u6_collaborative.utils_6_13_baselines import ItemKNNModel
                self.model  =   ItemKNNModel(self.cfg)
            else:
                message =   f"Tipo de modelo desconhecido: {self.model_type}"
                log_and_print(path_log, message, "error")
                raise ValueError(message)

            self.model.n_users, self.model.n_items  =   self.n_users, self.n_items
            self.model.load_model(get_model_path(self.cfg, self.model_type))

            #   Modelos que precisam da matriz de treino na inferência
            if self.model_type in ('CDAE', 'ItemKNN'):
                self.model.set_train_matrix(self.train_matrix)

        except Exception as e:
            message =   f"Erro ao carregar o modelo {self.model_type}: {str(e)}"
            log_and_print(path_log, message, "error")
            raise ValueError(message)

    def _get_item_similarity(self) -> np.ndarray:
        if self._item_similarity is None:
            embeddings  =   build_item_embeddings(self.train_matrix, seed=get_seed(self.cfg))
            self._item_similarity   =   cosine_similarity_matrix(embeddings)
        return self._item_similarity

    """
        Previsão de scores em batch (n_users_batch x n_items)
    """
    def predict_batch(self, user_indices: np.ndarray, top_k: int = None):
        return np.asarray(self.model.predict_scores(np.asarray(user_indices)), dtype=np.float64)

    """
        Gera recomendações para todos os utilizadores usando processamento em batch
    """
    def recommend_for_all_users(self):
        top_k       =   self.cfg.recommendation_top_k
        batch_size  =   self.cfg.recommendation_batch_size

        all_recommendations =   {}
        user_ids        =   list(self.user_to_idx.keys())
        user_indices    =   np.array([self.user_to_idx[user_id] for user_id in user_ids])

        for start in range(0, len(user_indices), batch_size):
            end             =   min(start + batch_size, len(user_indices))
            batch_indices   =   user_indices[start:end]

            message =   f"Processando batch {start//batch_size + 1}/{(len(user_indices)-1)//batch_size + 1}"
            log_and_print(self.cfg.path_log, message, "normal")

            batch_recommendations   =   self.recommend_for_user_batch(batch_indices, top_k)

            for i, user_idx in enumerate(batch_indices):
                all_recommendations[str(self.idx_to_user[int(user_idx)])]   =   batch_recommendations[i]

        output_path =   os.path.join(get_model_dir(self.cfg, self.model_type), 'recommendations.json')
        save_json(output_path, all_recommendations)

        return all_recommendations

    """
        Gera recomendações para um batch de utilizadores
    """
    def recommend_for_user_batch(self, user_indices: np.ndarray, top_k: int = None):
        if top_k is None:
            top_k   =   int(self.cfg.recommendation_top_k)

        batch_scores    =   self.predict_batch(user_indices)
        diversify       =   self.cfg.diversify

        all_recommendations =   []
        for i, user_idx in enumerate(user_indices):
            raw_scores  =   batch_scores[i]
            scores      =   raw_scores.copy()

            #   Remover itens já vistos e itens frios (a mesma regra do Evaluator)
            scores[self.train_matrix[user_idx] > 0] =   -np.inf
            scores[self.cold_items_mask]            =   -np.inf

            if diversify:
                top_indices =   mmr_select(scores, self._get_item_similarity(), top_k, self.cfg.diversity_factor,
                                       pool_size=getattr(self.cfg, 'mmr_candidate_pool', 200))
            else:
                top_indices =   top_k_indices(scores, top_k)

            recommendations =   []
            for idx in top_indices:
                item_id =   self.idx_to_item[int(idx)]
                recommendations.append({
                    'item_id':      item_id,
                    'item_name':    self.item_info.get(item_id, 'Desconhecido'),
                    'score':        float(raw_scores[idx])
                })
            all_recommendations.append(recommendations)

        return all_recommendations

    """
        Gera recomendações para uma amostra de utilizadores
    """
    def sample_recommendations(self, num_users: int = None):
        if num_users is None:
            num_users   =   int(self.cfg.sample_users)

        user_ids    =   list(self.user_to_idx.keys())[:num_users]
        sample_recommendations  =   {}

        for user_id in user_ids:
            user_idx    =   self.user_to_idx[user_id]
            sample_recommendations[str(user_id)]    =   self.recommend_for_user_batch(np.array([user_idx]))[0]

        return sample_recommendations


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    #   Ler argumentos
    model_type  =   'BPR'
    if len(sys.argv) > 1:
        requested   =   {m.lower(): m for m in SUPPORTED_MODELS}.get(sys.argv[1].lower())
        if requested is None:
            log_and_print(path_log, f"Tipo de modelo inválido: {sys.argv[1]}. Válidos: {SUPPORTED_MODELS}. Usando BPR como padrão.", "error")
        else:
            model_type  =   requested

    recommender =   Recommender(config=cfg, model_type=model_type)

    log_and_print(path_log, f"A gerar recomendações para todos os utilizadores com modelo {model_type}...", "normal")
    all_recommendations =   recommender.recommend_for_all_users()
    log_and_print(path_log, f"Recomendações geradas para {len(all_recommendations)} utilizadores.", "info")

    sample_recs =   recommender.sample_recommendations(3)

    log_and_print(path_log, f"\nRecomendações de amostra para modelo {model_type}:", "normal")
    for user_id, recs in sample_recs.items():
        log_and_print(path_log, f"\nUtilizador: {user_id}", "normal")
        for i, rec in enumerate(recs, 1):
            log_and_print(path_log, f"{i}. {rec['item_name']} (Score: {rec['score']:.4f})", "normal")


if __name__ == "__main__":
    main()
