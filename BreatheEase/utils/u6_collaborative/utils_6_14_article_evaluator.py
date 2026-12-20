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
import os
from typing import Dict, List, Optional

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_11_article_recommender import ArticleRecommender
from utils.u6_collaborative.utils_6_12_common import (
    read_split, get_model_dir, load_json, save_json, get_seed
)

MODEL_TYPES     =   ['BPR', 'WMF', 'CDAE', 'MostPop', 'ItemKNN', 'Random', 'ensemble']
BASELINE_NAMES  =   ['Baseline-RandomArticles', 'Baseline-MostPopArticles', 'Baseline-TFIDF-Own']


class ArticleEvaluator:
    """
        Avalia as recomendações de ARTIGOS com métricas top-k.

        Ground truth (relevância por entidades de teste):
            Um artigo é relevante para o utilizador u se contiver pelo menos m das entidades
            que u usou no conjunto de TESTE (test.csv). Os artigos do próprio utilizador estão
            excluídos dos candidatos, por isso a relevância vem apenas das entidades. Reportam-se
            m = 1 e m = 2 (mais exigente).

        Métricas: precision@k, hit_ratio@k, ndcg@k e mrr (por m), coverage@k, diversity@k
        (TF-IDF intra-lista), ano médio, % de utilizadores com recomendações e taxa de artigos próprios
    """
    def __init__(self, config: MyConfiguration, min_overlaps: List[int] = None):
        self.cfg            =   config
        self.k              =   int(self.cfg.evaluation_top_k)
        self.min_overlaps   =   min_overlaps or [1, 2]
        self.seed           =   get_seed(config)

        self.ar         =   ArticleRecommender(config)
        self.n_articles =   len(self.ar.article_ids)

        self.test_df    =   read_split(self.cfg.path_06_collaborative_test_csv_file)
        self.train_df   =   read_split(self.cfg.path_06_collaborative_train_csv_file)

        self._tfidf     =   None
        self.own_exclusion_coverage_pct =   0.0
        self.eval_users =   self._build_eval_users()

    # ------------------------------------------------------------------ preparação
    def _build_eval_users(self) -> Dict[str, Dict]:
        """user_id -> {'entities': set(idx), 'own': set(idx), 'relevance': counts por artigo}"""
        users   =   {}
        if len(self.test_df) == 0:
            return users

        resolved    =   0
        for user_id, group in self.test_df.groupby('user'):
            entities    =   set()
            for item, item_name in zip(group['item'], group['item_name'] if 'item_name' in group else [None] * len(group)):
                idx =   self.ar.resolve_entity(item, item_name)
                if idx is not None:
                    entities.add(idx)
                    resolved    +=  1
            if not entities:
                continue

            counts  =   np.zeros(self.n_articles, dtype=np.int32)
            for idx in entities:
                counts[self.ar.entity_articles[idx]]    +=  1

            own =   self.ar.own_articles(user_id)
            if own:
                counts[np.fromiter(own, dtype=np.int64)]    =   0

            #   Ano de corte do utilizador: primeira interação de teste 
            #       o perfil TF-IDF só usa artigos anteriores a este ano
            cutoff  =   int(group['year'].min()) if 'year' in group.columns and group['year'].notna().any() else None

            users[str(user_id)] =   {'entities': entities, 'own': own, 'relevance': counts, 'cutoff': cutoff}

        with_own    =   sum(1 for d in users.values() if d['own'])
        self.own_exclusion_coverage_pct =   100.0 * with_own / max(len(users), 1)
        log_and_print(
            self.cfg.path_log,
            f"Utilizadores de avaliação (artigos): {len(users)} | entidades de teste ligadas a artigos: {resolved} "
            f"| utilizadores com artigos próprios identificados: {with_own} ({self.own_exclusion_coverage_pct:.1f}%)",
            "info"
        )
        if users and self.own_exclusion_coverage_pct < 50:
            log_and_print(
                self.cfg.path_log,
                "Menos de 50% dos utilizadores ligados aos seus artigos: os artigos próprios contam como relevantes "
                "(contêm as entidades de teste) e os resultados de artigos NÃO são válidos.",
                "error"
            )
        return users

    def _get_tfidf(self):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts   =   [f"{t} {a}" for t, a in zip(self.ar.article_title, self.ar.article_abstract)]
            vectorizer  =   TfidfVectorizer(stop_words='english', max_features=20000, min_df=2, sublinear_tf=True)
            self._tfidf =   vectorizer.fit_transform(texts)
        return self._tfidf

    # ------------------------------------------------------------------ baselines
    def baseline_random(self) -> Dict[str, List[int]]:
        base    =   0 if self.seed is None else self.seed
        recs    =   {}
        for i, (user_id, data) in enumerate(self.eval_users.items()):
            rng         =   np.random.default_rng([base, i])
            candidates  =   np.setdiff1d(np.arange(self.n_articles), np.fromiter(data['own'], dtype=np.int64), assume_unique=False)
            recs[user_id]   =   rng.choice(candidates, size=min(self.k, len(candidates)), replace=False).tolist()
        return recs

    def baseline_most_pop(self) -> Dict[str, List[int]]:
        """Artigos ordenados pela soma da popularidade (nº de utilizadores no treino) das suas entidades."""
        entity_pop  =   np.zeros(len(self.ar.entity_articles))
        if len(self.train_df) > 0:
            users_per_item  =   self.train_df.groupby(['item', 'item_name'] if 'item_name' in self.train_df else ['item'])['user'].nunique()
            for key, n_users in users_per_item.items():
                item, item_name =   (key if isinstance(key, tuple) else (key, None))
                idx =   self.ar.resolve_entity(item, item_name)
                if idx is not None:
                    entity_pop[idx] =   max(entity_pop[idx], n_users)

        article_pop =   np.zeros(self.n_articles)
        for idx, articles in enumerate(self.ar.entity_articles):
            if len(articles) and entity_pop[idx] > 0:
                article_pop[articles]   +=  entity_pop[idx]

        ranking =   np.argsort(-article_pop, kind='stable')
        recs    =   {}
        for user_id, data in self.eval_users.items():
            own     =   data['own']
            chosen  =   []
            for article_idx in ranking:
                if int(article_idx) not in own:
                    chosen.append(int(article_idx))
                    if len(chosen) == self.k:
                        break
            recs[user_id]   =   chosen
        return recs

    def baseline_tfidf_own(self) -> Dict[str, List[int]]:
        """Perfil TF-IDF = média dos artigos do utilizador anteriores à sua primeira interação de teste."""
        from sklearn.preprocessing import normalize
        import scipy.sparse as sp

        tfidf   =   self._get_tfidf()

        recs    =   {}
        user_ids    =   list(self.eval_users.keys())
        profiles    =   []
        has_profile =   []
        for user_id in user_ids:
            own     =   np.fromiter(self.eval_users[user_id]['own'], dtype=np.int64)
            cutoff  =   self.eval_users[user_id]['cutoff']
            if len(own) and cutoff is not None:
                own =   own[(self.ar.article_year[own] > 0) & (self.ar.article_year[own] < cutoff)]
            if len(own) == 0:
                profiles.append(sp.csr_matrix((1, tfidf.shape[1])))
                has_profile.append(False)
            else:
                profiles.append(sp.csr_matrix(tfidf[own].mean(axis=0)))
                has_profile.append(True)

        for start in range(0, len(user_ids), 500):
            batch_ids   =   user_ids[start:start + 500]
            matrix      =   normalize(sp.vstack(profiles[start:start + 500]))
            scores      =   (matrix @ tfidf.T).toarray()
            for row, user_id in enumerate(batch_ids):
                if not has_profile[start + row]:
                    recs[user_id]   =   []
                    continue
                own =   self.eval_users[user_id]['own']
                if own:
                    scores[row, np.fromiter(own, dtype=np.int64)]   =   -np.inf
                top =   np.argpartition(-scores[row], self.k - 1)[:self.k]
                recs[user_id]   =   top[np.argsort(-scores[row, top])].tolist()
        return recs

    # ------------------------------------------------------------------ métricas
    def evaluate_lists(self, recs: Dict[str, List[int]], user_ids=None) -> Dict:
        k           =   self.k
        discounts   =   1.0 / np.log2(np.arange(2, k + 2))
        tfidf       =   self._get_tfidf()

        per_m   =   {m: {'precision': [], 'hit': [], 'ndcg': [], 'rr': []} for m in self.min_overlaps}
        all_articles    =   []
        diversities     =   []
        years           =   []
        lengths         =   []
        own_hits, total_recs, users_with_recs   =   0, 0, 0

        selected_users  =   self.eval_users if user_ids is None else {u: self.eval_users[u] for u in user_ids if u in self.eval_users}

        for user_id, data in selected_users.items():
            lst =   [a for a in recs.get(user_id, [])][:k]
            if lst:
                users_with_recs +=  1
                all_articles.extend(lst)
                total_recs  +=  len(lst)
                own_hits    +=  sum(1 for a in lst if a in data['own'])
                lengths.extend(float(self.ar.article_n_entities[a]) for a in lst)
                valid_years =   [self.ar.article_year[a] for a in lst if self.ar.article_year[a] > 0]
                if valid_years:
                    years.append(float(np.mean(valid_years)))
                if len(lst) > 1:
                    sub     =   tfidf[lst]
                    sims    =   (sub @ sub.T).toarray()
                    n       =   len(lst)
                    diversities.append(1.0 - float(np.clip((sims.sum() - np.trace(sims)) / (n * (n - 1)), 0, 1)))

            for m in self.min_overlaps:
                relevant    =   data['relevance'] >= m
                n_relevant  =   int(relevant.sum())
                if n_relevant == 0:
                    continue        # sem artigos relevantes no pool: utilizador não avaliável para este m
                hits    =   relevant[lst].astype(np.float64) if lst else np.zeros(0)
                dcg     =   float(np.sum(hits * discounts[:len(hits)]))
                idcg    =   float(np.sum(discounts[:min(n_relevant, k)]))
                first   =   np.where(hits > 0)[0]
                per_m[m]['precision'].append(hits.sum() / k)
                per_m[m]['hit'].append(1.0 if hits.sum() > 0 else 0.0)
                per_m[m]['ndcg'].append(dcg / idcg if idcg > 0 else 0.0)
                per_m[m]['rr'].append(1.0 / (first[0] + 1) if len(first) else 0.0)

        n_users =   len(selected_users)
        metrics =   {
            'n_users_evaluated':    n_users,
            'mean_article_entities': float(np.mean(lengths)) if lengths else 0.0,
            'users_with_recs_pct':  100.0 * users_with_recs / max(n_users, 1),
            'coverage@k':           len(set(all_articles)) / max(self.n_articles, 1),
            'diversity@k':          float(np.mean(diversities)) if diversities else 0.0,
            'mean_year':            float(np.mean(years)) if years else 0.0,
            'own_article_rate':     own_hits / max(total_recs, 1),
        }
        for m in self.min_overlaps:
            values  =   per_m[m]
            metrics[f'm{m}'] =   {
                'precision@k':  float(np.mean(values['precision'])) if values['precision'] else 0.0,
                'hit_ratio@k':  float(np.mean(values['hit'])) if values['hit'] else 0.0,
                'ndcg@k':       float(np.mean(values['ndcg'])) if values['ndcg'] else 0.0,
                'mrr':          float(np.mean(values['rr'])) if values['rr'] else 0.0,
                'n_users':      len(values['precision']),
            }
        return metrics

    # ------------------------------------------------------------------ pipeline
    def _load_model_lists(self, model_type: str) -> Optional[Dict[str, List[int]]]:
        path    =   os.path.join(get_model_dir(self.cfg, model_type), 'article_recommendations.json')
        data    =   load_json(path)
        if not data:
            return None
        recs    =   {}
        for user_id, articles in data.items():
            recs[str(user_id)]  =   [self.ar.article_index[str(a['article_id'])]
                                     for a in articles if str(a.get('article_id')) in self.ar.article_index]
        return recs

    def run(self) -> Dict:
        path_log    =   self.cfg.path_log
        if getattr(self.cfg, 'final_fit', False):
            log_and_print(path_log, "final_fit ativo: avaliação de artigos ignorada (métricas não seriam válidas).", "warning")
            return {}
        if not self.eval_users:
            log_and_print(path_log, "Sem utilizadores para avaliar artigos (test.csv vazio ou entidades não ligadas)", "error")
            return {}

        results     =   {}
        all_recs    =   {}
        for model_type in MODEL_TYPES:
            recs    =   self._load_model_lists(model_type)
            if recs is None:
                continue
            label   =   'Ensemble' if model_type == 'ensemble' else model_type
            log_and_print(path_log, f"Avaliando artigos: {label}...", "normal")
            all_recs[label] =   recs
            results[label]  =   self.evaluate_lists(recs)

        for name, builder in [('Baseline-RandomArticles', self.baseline_random),
                              ('Baseline-MostPopArticles', self.baseline_most_pop),
                              ('Baseline-TFIDF-Own', self.baseline_tfidf_own)]:
            log_and_print(path_log, f"Avaliando {name}...", "normal")
            all_recs[name]  =   builder()
            results[name]   =   self.evaluate_lists(all_recs[name])

        #   Comparação justa com o baseline TF-IDF: só os utilizadores com artigos anteriores ao teste.
        #       O TF-IDF não consegue recomendar a quem não tem histórico; esses contam como zero acima.
        history_users   =   [u for u, lst in all_recs.get('Baseline-TFIDF-Own', {}).items() if lst]
        if history_users:
            log_and_print(path_log, f"Subconjunto com histórico de artigos: {len(history_users)} utilizadores "
                                    f"({100 * len(history_users) / max(len(self.eval_users), 1):.1f}%)", "info")
            for name, recs in all_recs.items():
                results[name]['only_users_with_history']    =   self.evaluate_lists(recs, user_ids=history_users)

        #   Ganho face ao baseline de artigos populares
        reference   =   results.get('Baseline-MostPopArticles')
        if reference:
            for name, metrics in results.items():
                for m in self.min_overlaps:
                    base    =   reference[f'm{m}']['precision@k']
                    metrics[f'm{m}']['lift_precision_vs_mostpop']   =   (
                        metrics[f'm{m}']['precision@k'] / base if base > 0 else None
                    )

        for metrics in results.values():
            metrics['own_exclusion_coverage_pct']   =   self.own_exclusion_coverage_pct

        #   Ganho no subconjunto com histórico
        sub_ref =   results.get('Baseline-MostPopArticles', {}).get('only_users_with_history')
        if sub_ref:
            for name, metrics in results.items():
                sub =   metrics.get('only_users_with_history')
                if not sub:
                    continue
                for m in self.min_overlaps:
                    base    =   sub_ref[f'm{m}']['precision@k']
                    sub[f'm{m}']['lift_precision_vs_mostpop']   =   sub[f'm{m}']['precision@k'] / base if base > 0 else None

        output_path =   getattr(self.cfg, 'path_06_collaborative_article_evaluation_json_file', None) or os.path.join(
            os.path.dirname(self.cfg.path_06_collaborative_models_comparison_json_file), 'article_evaluation_results.json'
        )
        save_json(output_path, results)
        log_and_print(path_log, f"Avaliação de artigos guardada em {output_path}", "success")

        self._log_table(results)
        return results

    def _log_table(self, results: Dict):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, f"=== AVALIAÇÃO DE ARTIGOS (k={self.k}) ===", "normal")
        for m in self.min_overlaps:
            log_and_print(path_log, f"--- Relevante = artigo com >= {m} entidade(s) de teste do utilizador ---", "info")
            for name, metrics in results.items():
                v   =   metrics[f'm{m}']
                log_and_print(
                    path_log,
                    f"{name:26s} P={v['precision@k']:.4f} HR={v['hit_ratio@k']:.4f} NDCG={v['ndcg@k']:.4f} "
                    f"MRR={v['mrr']:.4f} | Cov={metrics['coverage@k']:.4f} Div={metrics['diversity@k']:.4f} "
                    f"| Ents/artigo={metrics['mean_article_entities']:.1f} | utilizadores com recs={metrics['users_with_recs_pct']:.1f}%",
                    "info"
                )


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)

    evaluator   =   ArticleEvaluator(cfg)
    evaluator.run()


if __name__ == "__main__":
    main()
