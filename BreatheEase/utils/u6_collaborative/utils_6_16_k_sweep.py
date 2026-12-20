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

"""
    Varrimento do valor de k: avalia os modelos JÁ TREINADOS para vários k, sem retreinar.
    k só define quantos itens se consideram nas métricas top-k. Não altera o treino
    os pesos do ensemble são os do ensemble_weights.json (calculados com o k do treino) e ficam FIXOS em todos os k.

    Configuração (config.ini, secção [EVALUATION], opcional):
        k_sweep_values = 3,5,10,20        (por omissão: 3,5,10,20)

    Resultados (em <pasta da comparação>/):
        k_sweep_results.json   {k: {modelo: {métrica: valor}}}
        k_sweep_results.csv    tabela longa (k, modelo, métrica, valor)
    Não altera nenhum ficheiro de modelos nem os resultados da comparação principal.
"""
import os
import sys
import configparser

import pandas as pd

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u0_system.utils_0_0_system import get_project_root_dir
from utils.u6_collaborative.utils_6_7_model_comparator import ModelComparator, LEARNED_MODELS, BASELINES
from utils.u6_collaborative.utils_6_12_common import save_json

DEFAULT_K_VALUES    =   [3, 5, 10, 20]
SHOWN_METRICS       =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k', 'mrr', 'coverage@k']


def read_k_values(root: str):
    path    =   os.path.join(root, "config", "config.ini")
    parser  =   configparser.ConfigParser(interpolation=None)
    try:
        parser.read(path, encoding="utf-8")
        raw =   parser["EVALUATION"].get("k_sweep_values", "").strip()
        values  =   [int(x) for x in raw.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
        return values or DEFAULT_K_VALUES
    except Exception:
        return DEFAULT_K_VALUES


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    os.makedirs(cfg.dir_info_collaborative, exist_ok=True)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    if getattr(cfg, 'final_fit', False):
        log_and_print(path_log, "final_fit ativo: o varrimento de k não é válido neste modo.", "error")
        sys.exit(1)

    k_values    =   sorted(set(read_k_values(get_project_root_dir())))
    original_k  =   cfg.evaluation_top_k
    log_and_print(path_log, "VARRIMENTO DE k", "title")
    log_and_print(path_log, f"Valores de k: {k_values} (k do treino: {original_k})", "info")

    comparator  =   ModelComparator(cfg)
    if len(comparator.test_df) == 0:
        log_and_print(path_log, "Conjunto de teste vazio: corra primeiro o action_1", "error")
        sys.exit(1)

    #   Carregar cada modelo uma única vez
    models  =   {}
    for name in LEARNED_MODELS + BASELINES:
        try:
            models[name]    =   comparator._load_model(name)
        except Exception as e:
            log_and_print(path_log, f"Modelo {name} não carregado: {e}", "error")

    if getattr(cfg, 'enable_ensemble', True):
        try:
            from utils.u6_collaborative.utils_6_9_ensemble_recommender import EnsembleRecommender
            models['Ensemble']  =   EnsembleRecommender(cfg)
        except Exception as e:
            log_and_print(path_log, f"Ensemble não carregado: {e}", "error")

    results =   {}
    for k in k_values:
        cfg.evaluation_top_k    =   k
        results[str(k)]         =   {}
        for name, model in models.items():
            log_and_print(path_log, f"k={k}: {name}...", "normal")
            results[str(k)][name]   =   comparator._evaluate(name, model, comparator.test_df, save_per_user=False)
    cfg.evaluation_top_k    =   original_k

    out_dir =   os.path.dirname(cfg.path_06_collaborative_models_comparison_json_file)
    save_json(os.path.join(out_dir, 'k_sweep_results.json'), results)

    rows    =   []
    for k, per_model in results.items():
        for name, metrics in per_model.items():
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    rows.append({'k': int(k), 'model': name, 'metric': metric, 'value': float(value)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'k_sweep_results.csv'), index=False)

    #   Tabela no log
    for metric in SHOWN_METRICS:
        log_and_print(path_log, f"\n=== {metric} por k ===", "normal")
        header  =   f"{'modelo':9s}" + "".join(f"{('k=' + str(k)):>10s}" for k in k_values)
        log_and_print(path_log, header, "info")
        for name in models:
            line    =   f"{name:9s}" + "".join(f"{results[str(k)][name].get(metric, float('nan')) * 100:9.2f}%" for k in k_values)
            log_and_print(path_log, line, "info")

    log_and_print(path_log, f"Varrimento de k concluído. Resultados em {out_dir}", "success")


if __name__ == "__main__":
    main()
