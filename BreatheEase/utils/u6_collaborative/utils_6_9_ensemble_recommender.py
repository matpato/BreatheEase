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
import pandas as pd
from typing import Dict, List, Optional
import os

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    load_mappings, load_train_matrix, get_cold_items_mask, get_model_path,
    build_item_embeddings, cosine_similarity_matrix, get_seed,
    rank_normalize_rows, minmax_rows, mmr_select, top_k_indices,
    load_ensemble_weights, save_json, get_model_dir
)


class EnsembleRecommender:
    """
        Ensemble de BPR + WMF + CDAE por soma ponderada de scores normalizados.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        self.user_to_idx, self.item_to_idx  =   load_mappings(self.cfg)
        self.n_users    =   len(self.user_to_idx)
        self.n_items    =   len(self.item_to_idx)

        #   A train_matrix tem de existir ANTES de load_models() (o CDAE precisa dela)
        self.train_matrix       =   load_train_matrix(self.cfg, self.n_users, self.n_items)
        self.cold_items_mask    =   get_cold_items_mask(self.train_matrix, getattr(self.cfg, 'min_item_interactions', 1))
        n_cold  =   int(self.cold_items_mask.sum())
        if n_cold > 0:
            log_and_print(self.cfg.path_log, f"{n_cold} itens frios serão excluídos das recomendações do ensemble", "warning")

        self.models =   {}
        self.load_models()

        self.score_normalization    =   getattr(self.cfg, 'score_normalization', 'minmax')
        if self.score_normalization not in ('minmax', 'rank'):
            log_and_print(self.cfg.path_log, f"score_normalization='{self.score_normalization}' inválido, a usar 'minmax'", "warning")
            self.score_normalization    =   'minmax'
        log_and_print(self.cfg.path_log, f"Método de normalização do ensemble: {self.score_normalization}", "info")

        processed_df    =   pd.read_csv(self.cfg.path_06_collaborative_processed_data_csv_file)
        self.item_info  =   processed_df[['item', 'item_name']].drop_duplicates('item').set_index('item')['item_name'].to_dict()
        self.idx_to_item    =   {v: k for k, v in self.item_to_idx.items()}
        self.idx_to_user    =   {v: k for k, v in self.user_to_idx.items()}

        self.weights    =   self.load_weights()
        self._item_similarity   =   None

    """
        Carrega todos os modelos treinados
    """
    def load_models(self):
        path_log    =   self.cfg.path_log
        try:
            from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel
            bpr_model   =   BPRModel(self.cfg)
            bpr_model.n_users, bpr_model.n_items    =   self.n_users, self.n_items
            bpr_model.load_model(get_model_path(self.cfg, 'BPR'))
            self.models['BPR']  =   bpr_model
        except Exception as e:
            log_and_print(path_log, f"Não foi possível carregar o modelo BPR: {str(e)}", "error")

        try:
            from utils.u6_collaborative.utils_6_3_model_wmf import WMFModel
            wmf_model   =   WMFModel(self.cfg)
            wmf_model.n_users, wmf_model.n_items    =   self.n_users, self.n_items
            wmf_model.load_model(get_model_path(self.cfg, 'WMF'))
            self.models['WMF']  =   wmf_model
        except Exception as e:
            log_and_print(path_log, f"Não foi possível carregar o modelo WMF: {str(e)}", "error")

        try:
            from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel
            cdae_model  =   CDAEModel(self.cfg)
            cdae_model.n_users, cdae_model.n_items  =   self.n_users, self.n_items
            cdae_model.load_model(self.cfg.path_06_collaborative_model_cdae)
            cdae_model.set_train_matrix(self.train_matrix)
            self.models['CDAE'] =   cdae_model
        except Exception as e:
            log_and_print(path_log, f"Não foi possível carregar o modelo CDAE: {str(e)}", "error")

    """
        Pesos: ficheiro gerado pelo comparator (validação); fallback = pesos iguais
    """
    def load_weights(self) -> Dict[str, float]:
        stored  =   load_ensemble_weights(self.cfg)
        weights =   {}
        if stored:
            weights =   {name: stored.get(name, 0.0) for name in self.models}
            source  =   "ensemble_weights.json (validação)"
        if not weights or sum(weights.values()) <= 0:
            weights =   {name: 1.0 for name in self.models}
            source  =   "pesos iguais (ensemble_weights.json não encontrado)"
            log_and_print(self.cfg.path_log, "Pesos do ensemble não encontrados: a usar pesos iguais", "warning")

        total   =   sum(weights.values())
        weights =   {name: w / total for name, w in weights.items()}
        log_and_print(self.cfg.path_log, f"Pesos do ensemble [{source}]: " +
                      ", ".join(f"{n}={w:.3f}" for n, w in weights.items()), "info")
        return weights

    def set_weights(self, weights: Dict[str, float]):
        selected    =   {name: float(weights.get(name, 0.0)) for name in self.models}
        total       =   sum(selected.values())
        if total <= 0:
            selected    =   {name: 1.0 for name in self.models}
            total       =   float(len(selected))
        self.weights    =   {name: w / total for name, w in selected.items()}

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        if self.score_normalization == 'rank':
            return rank_normalize_rows(scores)
        return minmax_rows(scores)

    """
        Scores combinados de TODOS os itens (n_users_batch x n_items), sem máscaras.
        É a interface usada pelo Evaluator.
    """
    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        user_indices    =   np.asarray(user_indices)
        combined        =   np.zeros((len(user_indices), self.n_items), dtype=np.float32)

        for name, model in self.models.items():
            weight  =   self.weights.get(name, 0.0)
            if weight <= 0:
                continue
            scores  =   np.asarray(model.predict_scores(user_indices), dtype=np.float32)
            combined    +=  weight * self._normalize(scores)

        return combined

    """
        Embeddings de itens para a métrica de diversidade (compatibilidade com o Evaluator)
    """
    def get_item_embeddings(self):
        if 'WMF' in self.models:
            return self.models['WMF'].item_factors
        return build_item_embeddings(self.train_matrix, seed=get_seed(self.cfg))

    def _get_item_similarity(self) -> np.ndarray:
        if self._item_similarity is None:
            embeddings  =   build_item_embeddings(self.train_matrix, seed=get_seed(self.cfg))
            self._item_similarity   =   cosine_similarity_matrix(embeddings)
        return self._item_similarity

    def _build_recommendations(self, scores_row: np.ndarray, user_idx: int, top_k: int) -> List[Dict]:
        scores  =   scores_row.astype(np.float64).copy()
        scores[self.train_matrix[user_idx] > 0] =   -np.inf
        scores[self.cold_items_mask]            =   -np.inf

        if self.cfg.diversify:
            top =   mmr_select(scores, self._get_item_similarity(), top_k, self.cfg.diversity_factor,
                              pool_size=getattr(self.cfg, 'mmr_candidate_pool', 200))
        else:
            top =   top_k_indices(scores, top_k)

        recommendations =   []
        for idx in top:
            item_id =   self.idx_to_item[int(idx)]
            recommendations.append({
                'item_id':      item_id,
                'item_name':    self.item_info.get(item_id, 'Desconhecido'),
                'score':        float(scores_row[idx])
            })
        return recommendations

    """
        Recomendações ensemble para um utilizador
    """
    def recommend_ensemble(self, user_id: str, top_k: int = 10) -> List[Dict]:
        if user_id not in self.user_to_idx:
            return []
        user_idx    =   self.user_to_idx[user_id]
        scores      =   self.predict_scores(np.array([user_idx]))[0]
        return self._build_recommendations(scores, user_idx, top_k)

    """
        Recomendações para todos os utilizadores (batch)
    """
    def recommend_for_all_users(self, top_k: int = 10) -> Dict:
        path_log    =   self.cfg.path_log
        batch_size  =   int(self.cfg.recommendation_batch_size)
        user_ids    =   list(self.user_to_idx.keys())
        all_recommendations =   {}

        for start in range(0, len(user_ids), batch_size):
            batch_ids       =   user_ids[start:start + batch_size]
            batch_indices   =   np.array([self.user_to_idx[u] for u in batch_ids])
            log_and_print(path_log, f"Ensemble: batch {start // batch_size + 1}/{(len(user_ids) - 1) // batch_size + 1}", "normal")

            batch_scores    =   self.predict_scores(batch_indices)
            for row, user_id in enumerate(batch_ids):
                all_recommendations[str(user_id)]   =   self._build_recommendations(batch_scores[row], batch_indices[row], top_k)

        output_path =   os.path.join(get_model_dir(self.cfg, 'ensemble'), 'recommendations.json')
        save_json(output_path, all_recommendations)
        log_and_print(path_log, f"Recomendações do ensemble guardadas em {output_path}", "success")

        return all_recommendations


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    if not getattr(cfg, 'enable_ensemble', True):
        log_and_print(path_log, "Ensemble desativado no config.ini ([ENSEMBLE] enable_ensemble = false)", "warning")
        return

    ensemble    =   EnsembleRecommender(cfg)
    if not ensemble.models:
        log_and_print(path_log, "Nenhum modelo disponível para o ensemble", "error")
        return

    log_and_print(path_log, f"Modelos no ensemble: {list(ensemble.models.keys())}", "info")
    log_and_print(path_log, "A gerar recomendações ensemble para todos os utilizadores...", "normal")

    all_recommendations =   ensemble.recommend_for_all_users(top_k=cfg.recommendation_top_k)
    log_and_print(path_log, f"Recomendações ensemble geradas para {len(all_recommendations)} utilizadores.", "info")

    for user_id in list(all_recommendations.keys())[:3]:
        log_and_print(path_log, f"\nUtilizador: {user_id}", "normal")
        for i, rec in enumerate(all_recommendations[user_id], 1):
            log_and_print(path_log, f"{i}. {rec['item_name']} (Score: {rec['score']:.4f})", "normal")


if __name__ == "__main__":
    main()
