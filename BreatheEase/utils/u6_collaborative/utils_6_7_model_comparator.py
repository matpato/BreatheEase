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
from typing import Dict, List, Optional

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_6_evaluator import Evaluator
from utils.u6_collaborative.utils_6_12_common import (
    load_mappings, load_train_matrix, read_split, get_validation_path, get_cold_items_mask,
    get_model_path, get_model_dir, build_item_embeddings, get_seed,
    save_ensemble_weights, save_json
)

#   Métricas de exatidão usadas para ordenar os modelos
ACCURACY_METRICS    =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k', 'mrr']
#   Métricas "beyond accuracy" (reportadas, mas NÃO entram na escolha do melhor modelo)
BEYOND_METRICS      =   ['coverage@k', 'diversity@k', 'novelty@k', 'serendipity@k', 'gini@k']
BASELINES           =   ['MostPop', 'Random', 'ItemKNN']
LEARNED_MODELS      =   ['BPR', 'WMF', 'CDAE']


class ModelComparator:
    """
        Compara BPR, WMF, CDAE, os baselines (MostPop, Random, ItemKNN) e o Ensemble com o MESMO
        avaliador, a mesma matriz de treino e a mesma máscara de itens frios.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg        =   config
        self.evaluator  =   Evaluator(config)

        self.user_to_idx, self.item_to_idx  =   load_mappings(self.cfg)
        self.n_users    =   len(self.user_to_idx)
        self.n_items    =   len(self.item_to_idx)

        self.train_matrix   =   load_train_matrix(self.cfg, self.n_users, self.n_items)
        self.cold_mask      =   get_cold_items_mask(self.train_matrix, getattr(self.cfg, 'min_item_interactions', 1))
        self.embeddings     =   build_item_embeddings(self.train_matrix, seed=get_seed(self.cfg))

        self.test_df    =   read_split(self.cfg.path_06_collaborative_test_csv_file)
        self.val_df     =   read_split(get_validation_path(self.cfg))

    # ------------------------------------------------------------------ carregamento
    def _load_model(self, name: str):
        path    =   get_model_path(self.cfg, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Modelo {name} não encontrado: {path}")

        if name == 'BPR':
            from utils.u6_collaborative.utils_6_2_model_bpr import BPRModel
            model   =   BPRModel(self.cfg)
        elif name == 'WMF':
            from utils.u6_collaborative.utils_6_3_model_wmf import WMFModel
            model   =   WMFModel(self.cfg)
        elif name == 'CDAE':
            from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel
            model   =   CDAEModel(self.cfg)
        elif name == 'MostPop':
            from utils.u6_collaborative.utils_6_5_item_popularity import MostPopModel
            model   =   MostPopModel(self.cfg)
        elif name == 'Random':
            from utils.u6_collaborative.utils_6_13_baselines import RandomModel
            model   =   RandomModel(self.cfg)
        elif name == 'ItemKNN':
            from utils.u6_collaborative.utils_6_13_baselines import ItemKNNModel
            model   =   ItemKNNModel(self.cfg)
        else:
            raise ValueError(f"Modelo desconhecido: {name}")

        model.n_users, model.n_items    =   self.n_users, self.n_items
        model.load_model(path)
        if name in ('CDAE', 'ItemKNN'):
            model.set_train_matrix(self.train_matrix)
        return model

    # ------------------------------------------------------------------ avaliação
    def _evaluate(self, name: str, model, df: pd.DataFrame, save_per_user: bool) -> Dict:
        return self.evaluator.evaluate_model(
            df, model=model, user_to_idx=self.user_to_idx, item_to_idx=self.item_to_idx,
            train_matrix=self.train_matrix, model_type=name,
            exclude_items_mask=self.cold_mask, diversity_embeddings=self.embeddings,
            save_per_user=save_per_user
        )

    def _compute_ensemble_weights(self, models: Dict) -> Dict[str, float]:
        """Pesos proporcionais à precisão@k na VALIDAÇÃO (sem usar o teste)."""
        path_log    =   self.cfg.path_log
        names       =   [n for n in LEARNED_MODELS if n in models]
        if not names:
            return {}

        if len(self.val_df) == 0:
            log_and_print(path_log, "validation.csv vazio/inexistente: pesos do ensemble iguais", "warning")
            weights =   {n: 1.0 for n in names}
            meta    =   {'source': 'equal (sem validação)'}
        else:
            precisions  =   {}
            for name in names:
                res =   self._evaluate(name, models[name], self.val_df, save_per_user=False)
                precisions[name]    =   max(float(res.get('precision@k', 0.0)), 1e-6)
                log_and_print(path_log, f"Validação {name}: precision@k = {precisions[name]:.4f}", "info")
            weights =   precisions
            meta    =   {'source': 'validation', 'metric': 'precision@k', 'validation_precision': precisions}

        total   =   sum(weights.values())
        weights =   {n: w / total for n, w in weights.items()}
        meta['normalization']   =   getattr(self.cfg, 'score_normalization', 'minmax')
        path    =   save_ensemble_weights(self.cfg, weights, meta)
        log_and_print(path_log, f"Pesos do ensemble guardados em {path}: " +
                      ", ".join(f"{n}={w:.3f}" for n, w in weights.items()), "success")
        return weights

    # ------------------------------------------------------------------ pipeline
    def run_comparison(self) -> Dict:
        path_log    =   self.cfg.path_log

        if getattr(self.cfg, 'final_fit', False):
            log_and_print(path_log, "final_fit ativo: comparação ignorada (as métricas não seriam válidas).", "warning")
            return {}

        if len(self.test_df) == 0:
            log_and_print(path_log, "Conjunto de teste vazio", "error")
            return {}

        results     =   {}
        loaded      =   {}

        for name in LEARNED_MODELS + BASELINES:
            try:
                loaded[name]    =   self._load_model(name)
                log_and_print(path_log, f"Avaliando {name}...", "normal")
                results[name]   =   self._evaluate(name, loaded[name], self.test_df, save_per_user=True)
                self._save_model_results(name, results[name])
            except Exception as e:
                log_and_print(path_log, f"Erro ao avaliar {name}: {str(e)}", "error")
                results[name]   =   {"error": str(e)}

        #   Ensemble
        if getattr(self.cfg, 'enable_ensemble', True):
            try:
                weights =   self._compute_ensemble_weights(loaded)
                from utils.u6_collaborative.utils_6_9_ensemble_recommender import EnsembleRecommender
                ensemble    =   EnsembleRecommender(self.cfg)
                if weights:
                    ensemble.set_weights(weights)
                log_and_print(path_log, "Avaliando Ensemble...", "normal")
                results['Ensemble'] =   self._evaluate('Ensemble', ensemble, self.test_df, save_per_user=True)
                self._save_model_results('Ensemble', results['Ensemble'])
            except Exception as e:
                log_and_print(path_log, f"Erro ao avaliar Ensemble: {str(e)}", "error")
                results['Ensemble'] =   {"error": str(e)}

        save_json(self.cfg.path_06_collaborative_models_comparison_json_file, results)
        log_and_print(path_log, f"Resultados da comparação guardados em {self.cfg.path_06_collaborative_models_comparison_json_file}", "success")

        report  =   self.generate_summary_report(results)
        report_path =   os.path.join(os.path.dirname(self.cfg.path_06_collaborative_models_comparison_json_file), 'comparison_report.json')
        save_json(report_path, report)
        return results

    def _save_model_results(self, name: str, metrics: Dict):
        model_dir   =   get_model_dir(self.cfg, name)
        save_json(os.path.join(model_dir, 'evaluation_results.json'), metrics)

    # ------------------------------------------------------------------ relatório
    def generate_summary_report(self, results: Dict) -> Dict:
        path_log    =   self.cfg.path_log
        valid       =   {m: r for m, r in results.items() if isinstance(r, dict) and 'error' not in r}
        report      =   {}

        if not valid:
            log_and_print(path_log, "Nenhum modelo avaliado com sucesso", "error")
            return report

        #   Melhor por métrica
        best_per_metric =   {}
        for metric in ACCURACY_METRICS + BEYOND_METRICS:
            candidates  =   {m: r.get(metric) for m, r in valid.items() if metric in r}
            if candidates:
                best_per_metric[metric] =   max(candidates, key=candidates.get)
        report['best_per_metric']   =   best_per_metric

        #   Ranking médio nas métricas de exatidão (1 = melhor)
        ranks   =   {m: [] for m in valid}
        for metric in ACCURACY_METRICS:
            values  =   {m: r.get(metric, 0.0) for m, r in valid.items()}
            order   =   sorted(values, key=values.get, reverse=True)
            for position, m in enumerate(order, 1):
                ranks[m].append(position)
        mean_rank   =   {m: float(np.mean(v)) for m, v in ranks.items()}
        report['mean_rank_accuracy']    =   dict(sorted(mean_rank.items(), key=lambda kv: kv[1]))
        report['overall_best']          =   min(mean_rank, key=mean_rank.get)

        #   Melhor modelo aprendido e melhor baseline
        learned_candidates  =   {m: v for m, v in mean_rank.items() if m not in BASELINES}
        if learned_candidates:
            report['best_non_baseline'] =   min(learned_candidates, key=learned_candidates.get)

        #   Lift face ao MostPop
        if 'MostPop' in valid:
            lift    =   {}
            for m, r in valid.items():
                lift[m] =   {}
                for metric in ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k']:
                    base    =   valid['MostPop'].get(metric, 0.0)
                    lift[m][metric] =   float(r.get(metric, 0.0) / base) if base > 0 else None
            report['lift_vs_mostpop']   =   lift

        #   Score ponderado antigo (apenas informação / continuidade com o relatório)
        legacy_weights  =   {'precision@k': 2, 'recall@k': 2, 'ndcg@k': 2, 'hit_ratio@k': 1.5, 'map@k': 1.5,
                             'mrr': 1.5, 'coverage@k': 1, 'diversity@k': 1, 'novelty@k': 0.8, 'serendipity@k': 0.8}
        report['legacy_weighted_score'] =   {
            m: float(sum(r.get(metric, 0.0) * w for metric, w in legacy_weights.items())) for m, r in valid.items()
        }

        stored  =   self._read_weights()
        if stored:
            report['ensemble_weights']  =   stored

        #   Log
        log_and_print(path_log, "=== RESUMO DA COMPARAÇÃO ===", "normal")
        for metric in ACCURACY_METRICS + BEYOND_METRICS:
            line    =   " | ".join(f"{m}: {r.get(metric, float('nan')):.4f}" for m, r in valid.items())
            log_and_print(path_log, f"{metric:15s} {line}", "info")
        log_and_print(path_log, f"Ranking médio (exatidão): {report['mean_rank_accuracy']}", "info")
        log_and_print(path_log, f"Melhor modelo geral: {report['overall_best']}", "success")
        if 'MostPop' in valid:
            log_and_print(path_log, "Lift face ao MostPop (precision@k): " +
                          ", ".join(f"{m}={v['precision@k']:.2f}x" for m, v in report['lift_vs_mostpop'].items()
                                    if v['precision@k'] is not None), "info")
        return report

    def _read_weights(self) -> Optional[Dict]:
        from utils.u6_collaborative.utils_6_12_common import load_ensemble_weights
        return load_ensemble_weights(self.cfg)


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)

    comparator  =   ModelComparator(cfg)
    comparator.run_comparison()


if __name__ == "__main__":
    main()
