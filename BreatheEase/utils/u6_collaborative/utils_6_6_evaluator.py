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
import json
import os
import pickle
import warnings
from typing import Dict, List, Optional
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    build_interaction_matrix, get_model_dir, get_cold_items_mask, sanitize_for_json
)


class Evaluator:
    """
        Avaliador de modelos de recomendação (top-K).
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

    # ------------------------------------------------------------------ utilitários
    def _fmeasure(self, precision: float, recall: float) -> float:
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _create_default_metrics(self) -> Dict:
        return {
            'precision@k': 0.0, 'recall@k': 0.0, 'ndcg@k': 0.0, 'hit_ratio@k': 0.0,
            'f_measure@k': 0.0, 'fpr@k': 0.0, 'auc': 0.5,
            'coverage@k': 0.0, 'diversity@k': 0.5, 'novelty@k': 0.5, 'serendipity@k': 0.0,
            'map@k': 0.0, 'mrr': 0.0, 'gini@k': 0.0,
            'n_unique_items': 0, 'reachable_test_fraction': 0.0, 'n_eval_users': 0,
        }

    @staticmethod
    def _gini(counts: np.ndarray) -> float:
        counts  =   np.sort(np.asarray(counts, dtype=np.float64))
        total   =   counts.sum()
        n       =   len(counts)
        if n == 0 or total == 0:
            return 0.0
        index   =   np.arange(1, n + 1)
        return float((2 * np.sum(index * counts) - (n + 1) * total) / (n * total))

    def _compute_predictions(self, user_factors, item_factors, user_biases=None, item_biases=None) -> np.ndarray:
        scores  =   user_factors @ item_factors.T
        if item_biases is not None:
            scores  =   scores + item_biases[np.newaxis, :]
        if user_biases is not None:
            scores  =   scores + user_biases[:, np.newaxis]
        return scores

    def _calculate_diversity(self, top_items: np.ndarray, embeddings: Optional[np.ndarray]) -> float:
        """Diversidade intra-lista: 1 - semelhança média (cosseno) entre os itens de cada lista."""
        if embeddings is None or top_items.shape[1] < 2:
            return 0.5

        norms   =   np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0]   =   1.0
        emb     =   embeddings / norms
        k       =   top_items.shape[1]

        diversities =   []
        for start in range(0, len(top_items), 2000):
            chunk   =   emb[top_items[start:start + 2000]]                  # (u, k, d)
            sims    =   np.einsum('ukd,uld->ukl', chunk, chunk)             # (u, k, k)
            off_diag    =   (sims.sum(axis=(1, 2)) - np.trace(sims, axis1=1, axis2=2)) / (k * (k - 1))
            diversities.append(1.0 - np.clip(off_diag, 0.0, 1.0))
        return float(np.mean(np.concatenate(diversities)))

    def _calculate_novelty(self, top_items: np.ndarray, train_matrix: np.ndarray) -> float:
        popularity  =   np.sum(train_matrix > 0, axis=0)
        max_pop     =   popularity.max() if len(popularity) else 0
        if max_pop == 0:
            return 1.0
        return float(np.mean(1.0 - popularity[top_items] / max_pop))

    def _calculate_serendipity(self, top_items: np.ndarray, train_matrix: np.ndarray,
                               predictions: np.ndarray) -> float:
        popularity  =   np.sum(train_matrix > 0, axis=0)
        max_pop     =   popularity.max() if len(popularity) else 0
        if max_pop == 0:
            return 1.0

        surprise    =   1.0 - popularity[top_items] / max_pop
        rel         =   np.take_along_axis(predictions, top_items, axis=1).astype(np.float64)
        low, high   =   rel.min(axis=1, keepdims=True), rel.max(axis=1, keepdims=True)
        span        =   high - low
        rel_norm    =   np.where(span > 0, (rel - low) / np.where(span > 0, span, 1.0), 0.5)
        return float(np.mean(np.clip(np.mean(surprise * rel_norm, axis=1), 0, 1)))

    def _validate_metrics(self, metrics: Dict) -> Dict:
        path_log    =   self.cfg.path_log
        bounded     =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'coverage@k', 'diversity@k',
                         'novelty@k', 'serendipity@k', 'f_measure@k', 'auc', 'map@k', 'gini@k',
                         'reachable_test_fraction']
        validated   =   {}
        for metric, value in metrics.items():
            value   =   float(value)
            if np.isnan(value) or np.isinf(value):
                log_and_print(path_log, f"Métrica {metric} inválida ({value}), definindo como valor padrão", "warning")
                validated[metric]   =   0.5 if metric == 'auc' else 0.0
            elif value < 0:
                log_and_print(path_log, f"Métrica {metric} negativa ({value}), definindo como 0", "warning")
                validated[metric]   =   0.0
            elif value > 1 and metric in bounded:
                log_and_print(path_log, f"Métrica {metric} > 1 ({value}), limitando a 1", "warning")
                validated[metric]   =   1.0
            else:
                validated[metric]   =   value
        #   Contagens inteiras
        for key in ('n_unique_items', 'n_eval_users'):
            if key in validated:
                validated[key]  =   int(validated[key])
        return validated

    def _save_per_user_metrics(self, per_user_data: List[Dict], model_type: str):
        if not model_type:
            return
        try:
            model_dir   =   get_model_dir(self.cfg, model_type)
            os.makedirs(model_dir, exist_ok=True)
            per_user_path   =   os.path.join(model_dir, 'per_user_metrics.json')
            with open(per_user_path, 'w', encoding='utf-8') as f:
                json.dump(sanitize_for_json(per_user_data), f, indent=2, ensure_ascii=False)
            log_and_print(self.cfg.path_log, f"Métricas por utilizador guardadas em {per_user_path}", "success")
        except Exception as e:
            log_and_print(self.cfg.path_log, f"Erro ao guardar métricas por utilizador: {str(e)}", "error")

    # ------------------------------------------------------------------ avaliação
    """
        Avalia o desempenho de um modelo de recomendação.

        Fontes de previsões (por ordem de prioridade):
            1. predictions        : matriz (n_users x n_items) já calculada
            2. model              : objeto com predict_scores(user_indices)
            3. user_factors + item_factors (+ biases)
        Parâmetros:
            exclude_items_mask    : bool (n_items,) - itens que nunca podem ser recomendados (frios)
            diversity_embeddings  : (n_items, d) - embeddings comuns para a diversidade
            save_per_user         : False para avaliações auxiliares (ex: validação)
    """
    def evaluate_model(self, test_df: pd.DataFrame,
                       user_factors: np.ndarray = None,
                       item_factors: np.ndarray = None,
                       model: object = None,
                       user_to_idx: Dict = None,
                       item_to_idx: Dict = None,
                       train_matrix: np.ndarray = None,
                       model_type: str = None,
                       user_biases: np.ndarray = None,
                       item_biases: np.ndarray = None,
                       predictions: np.ndarray = None,
                       exclude_items_mask: np.ndarray = None,
                       diversity_embeddings: np.ndarray = None,
                       save_per_user: bool = True,
                       top_k: int = None) -> Dict:
        path_log    =   self.cfg.path_log
        k           =   int(top_k or self.cfg.evaluation_top_k)

        try:
            n_users =   len(user_to_idx)
            n_items =   len(item_to_idx)

            if test_df is None or len(test_df) == 0:
                log_and_print(path_log, "Conjunto de avaliação vazio", "error")
                return self._validate_metrics(self._create_default_metrics())

            #   ---- previsões
            if predictions is not None:
                scores_matrix   =   np.asarray(predictions)
            elif model is not None and hasattr(model, 'predict_scores'):
                scores_matrix   =   np.asarray(model.predict_scores(np.arange(n_users)))
            elif user_factors is not None and item_factors is not None:
                scores_matrix   =   self._compute_predictions(user_factors, item_factors, user_biases, item_biases)
            else:
                raise ValueError("É necessário fornecer 'predictions', 'model' ou user_factors+item_factors")

            if scores_matrix.shape != (n_users, n_items):
                raise ValueError(f"Dimensão das previsões {scores_matrix.shape} != ({n_users}, {n_items})")
            scores_matrix   =   scores_matrix.astype(np.float32, copy=False)

            test_matrix =   build_interaction_matrix(test_df, n_users, n_items, binary=True)
            seen_matrix =   (train_matrix > 0) if train_matrix is not None else np.zeros((n_users, n_items), dtype=bool)
            cold        =   np.asarray(exclude_items_mask, dtype=bool) if exclude_items_mask is not None else np.zeros(n_items, dtype=bool)

            #   ---- listas top-k e métricas por utilizador
            top_items   =   np.zeros((n_users, k), dtype=np.int64)
            per_user    =   []
            acc         =   {key: [] for key in ['precision', 'recall', 'ndcg', 'hit', 'ap', 'rr', 'auc', 'fpr']}
            reachable_total, test_total =   0, 0
            discounts   =   1.0 / np.log2(np.arange(2, k + 2))

            for u in range(n_users):
                blocked =   seen_matrix[u] | cold
                s       =   scores_matrix[u].copy()
                s[blocked]  =   -np.inf

                kk  =   min(k, int((~blocked).sum()))
                if kk == 0:
                    continue
                top =   np.argpartition(-s, kk - 1)[:kk]
                top =   top[np.argsort(-s[top], kind='stable')]
                top_items[u, :kk]   =   top
                if kk < k:
                    top_items[u, kk:]   =   top[-1]

                test_row    =   test_matrix[u] > 0
                n_actual    =   int(test_row.sum())
                if n_actual == 0:
                    continue

                candidates  =   ~blocked
                pos_mask    =   test_row & candidates
                n_pos       =   int(pos_mask.sum())
                reachable_total +=  n_pos
                test_total      +=  n_actual

                hits    =   test_row[top].astype(np.float64)
                n_hits  =   hits.sum()

                precision   =   n_hits / k
                recall      =   n_hits / n_actual
                dcg         =   float(np.sum(hits * discounts[:len(hits)]))
                idcg        =   float(np.sum(discounts[:min(n_actual, k)]))
                ndcg        =   dcg / idcg if idcg > 0 else 0.0
                #   AP@k padrão
                cum_hits    =   np.cumsum(hits)
                ap          =   float(np.sum(cum_hits / np.arange(1, len(hits) + 1) * hits) / min(k, n_actual))

                s_cand  =   s[candidates]
                pos_cand    =   pos_mask[candidates]
                n_neg   =   len(s_cand) - n_pos

                if n_pos > 0 and n_neg > 0:
                    ranks   =   rankdata(s_cand)
                    auc     =   (ranks[pos_cand].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
                    best    =   s_cand[pos_cand].max()
                    rr      =   1.0 / (1.0 + float((s_cand > best).sum()))
                    fpr     =   (kk - n_hits) / n_neg
                    acc['auc'].append(auc)
                    acc['fpr'].append(fpr)
                else:
                    rr  =   0.0

                acc['precision'].append(precision)
                acc['recall'].append(recall)
                acc['ndcg'].append(ndcg)
                acc['hit'].append(1.0 if n_hits > 0 else 0.0)
                acc['ap'].append(ap)
                acc['rr'].append(rr)

                per_user.append({
                    'user_idx': int(u), 'n_test_items': n_actual, 'hits': int(n_hits),
                    'precision@k': float(precision), 'recall@k': float(recall), 'ndcg@k': float(ndcg),
                    'ap@k': ap, 'rr': float(rr)
                })

            n_eval  =   len(acc['precision'])
            if n_eval == 0:
                log_and_print(path_log, "Nenhum utilizador com itens de teste", "error")
                return self._validate_metrics(self._create_default_metrics())

            precision   =   float(np.mean(acc['precision']))
            recall      =   float(np.mean(acc['recall']))

            metrics =   {
                'precision@k':  precision,
                'recall@k':     recall,
                'ndcg@k':       float(np.mean(acc['ndcg'])),
                'hit_ratio@k':  float(np.mean(acc['hit'])),
                'f_measure@k':  self._fmeasure(precision, recall),
                'fpr@k':        float(np.mean(acc['fpr'])) if acc['fpr'] else 0.0,
                'auc':          float(np.mean(acc['auc'])) if acc['auc'] else 0.5,
                'map@k':        float(np.mean(acc['ap'])),
                'mrr':          float(np.mean(acc['rr'])),
            }

            #   ---- métricas beyond-accuracy (todos os utilizadores)
            unique_items, counts    =   np.unique(top_items, return_counts=True)
            all_counts  =   np.zeros(n_items)
            all_counts[unique_items]    =   counts
            metrics['coverage@k']       =   len(unique_items) / n_items
            metrics['n_unique_items']   =   len(unique_items)
            metrics['gini@k']           =   self._gini(all_counts)

            embeddings  =   diversity_embeddings
            if embeddings is None and item_factors is not None:
                embeddings  =   item_factors
            if embeddings is None and model is not None and hasattr(model, 'get_item_embeddings'):
                try:
                    embeddings  =   model.get_item_embeddings()
                except Exception:
                    embeddings  =   None
            metrics['diversity@k']  =   self._calculate_diversity(top_items, embeddings)

            if train_matrix is not None:
                metrics['novelty@k']        =   self._calculate_novelty(top_items, train_matrix)
                metrics['serendipity@k']    =   self._calculate_serendipity(top_items, train_matrix, scores_matrix)
            else:
                metrics['novelty@k'], metrics['serendipity@k']  =   0.5, 0.0

            metrics['reachable_test_fraction']  =   reachable_total / max(test_total, 1)
            metrics['n_eval_users']             =   n_eval

            metrics =   self._validate_metrics(metrics)

            if save_per_user:
                self._save_per_user_metrics(per_user, model_type)

            message =   (
                f"Avaliação {model_type or ''} (k={k}, {n_eval} utilizadores): "
                f"P={metrics['precision@k']:.4f} R={metrics['recall@k']:.4f} "
                f"NDCG={metrics['ndcg@k']:.4f} HR={metrics['hit_ratio@k']:.4f} "
                f"MAP={metrics['map@k']:.4f} Cov={metrics['coverage@k']:.4f}"
            )
            log_and_print(path_log, message, "info")
            return metrics

        except Exception as e:
            log_and_print(path_log, f"Erro na avaliação: {str(e)}", "error")
            import traceback
            traceback.print_exc()
            return self._validate_metrics(self._create_default_metrics())

    """
        Guarda resultados de avaliação em JSON
    """
    def save_results(self, results: Dict, results_path: str = None) -> None:
        if results_path is None:
            results_path    =   self.cfg.path_06_collaborative_models_results_json_file

        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(sanitize_for_json(results), f, indent=4)

        log_and_print(self.cfg.path_log, f"Resultados da avaliação guardados em {results_path}", "info")


def main():
    """Avaliação rápida do BPR (exemplo). A comparação completa é feita no utils_6_7."""
    from utils.u6_collaborative.utils_6_12_common import load_mappings, load_train_matrix
    from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel

    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    evaluator   =   Evaluator(cfg)
    test_df     =   pd.read_csv(cfg.path_06_collaborative_test_csv_file)
    user_to_idx, item_to_idx    =   load_mappings(cfg)
    n_users, n_items            =   len(user_to_idx), len(item_to_idx)

    train_matrix    =   load_train_matrix(cfg, n_users, n_items)
    cold            =   get_cold_items_mask(train_matrix, getattr(cfg, 'min_item_interactions', 1))

    model   =   BPRModel(cfg)
    model.load_model()
    results =   evaluator.evaluate_model(
        test_df, model=model, user_to_idx=user_to_idx, item_to_idx=item_to_idx,
        train_matrix=train_matrix, model_type='BPR', exclude_items_mask=cold
    )
    evaluator.save_results(results)
    log_and_print(path_log, "Avaliação de exemplo concluída.", "success")


if __name__ == "__main__":
    main()
