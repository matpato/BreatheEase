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
    Repete o pipeline de avaliação com várias sementes e agrega média ± desvio-padrão.

    Uso (a ordem de prioridade é: argumentos > config.ini > valores por omissão):
        python utils/u6_collaborative/utils_6_15_multi_seed.py                    # lê config.ini (ver abaixo)
        python utils/u6_collaborative/utils_6_15_multi_seed.py 1 2 3              # sementes à escolha
        python utils/u6_collaborative/utils_6_15_multi_seed.py --models-only 1 2  # não repete processamento/split

    Sem argumentos (ex: quando corre via run.py, que não passa argumentos), lê do config.ini,
    secção [PARAMETERS]:
        multi_seed_seeds       = 42,43,44      (por omissão: 42,43,44,45,46)
        multi_seed_models_only = true          (por omissão: false)

    Cada execução define a variável de ambiente COLLAB_RANDOM_STATE (lida pelo MyConfiguration),
    por isso afeta amostragem, split, BPR, WMF, CDAE e baselines. Em cada semente corre:
        processamento (opcional) -> split (opcional) -> BPR -> WMF -> CDAE -> MostPop -> baselines -> comparação
    Os resultados ficam em <dir da comparação>/multi_seed/ :
        comparison_seed_<n>.json      métricas de TODOS os modelos nessa semente
        seed_<n>/                     cópia do comparison_report.json e do ensemble_weights.json dessa semente
        multi_seed_per_seed.csv       tabela longa (semente, modelo, métrica, valor) para comparar sementes
        multi_seed_summary.json       média/desvio/n por modelo e métrica + os valores de cada semente ('per_seed')
        multi_seed_table.csv          tabela média ± desvio
"""
import os
import sys
import json
import shutil
import configparser
import subprocess
from datetime import datetime

import numpy as np

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u0_system.utils_0_0_system import get_project_root_dir

COLLAB_DIR  =   "utils/u6_collaborative"

PIPELINE_STEPS  =   [
    ("utils_6_0_data_processor.py",      "Processamento de dados",   True),
    ("utils_6_1_train_test_split.py",    "Split treino/teste",       True),
    ("utils_6_2_model_bpr.py",           "BPR",                      False),
    ("utils_6_3_model_wmf.py",           "WMF",                      False),
    ("utils_6_4_model_cdae.py",          "CDAE",                     False),
    ("utils_6_5_item_popularity.py",     "MostPop",                  False),
    ("utils_6_13_baselines.py",          "Baselines",                False),
    ("utils_6_7_model_comparator.py",    "Comparação",               False),
]


def read_config_settings(root: str):
    """Lê multi_seed_seeds e multi_seed_models_only do config.ini ([PARAMETERS]). Devolve (seeds|None, models_only|None)."""
    path    =   os.path.join(root, "config", "config.ini")
    parser  =   configparser.ConfigParser(interpolation=None)
    try:
        parser.read(path, encoding="utf-8")
        section =   parser["PARAMETERS"]
    except Exception:
        return None, None

    seeds   =   None
    raw     =   section.get("multi_seed_seeds", "").strip()
    if raw:
        try:
            seeds   =   [int(x) for x in raw.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
        except ValueError:
            seeds   =   None
    models_only =   section.getboolean("multi_seed_models_only", fallback=None)
    return seeds, models_only


def run_seed(root: str, seed: int, models_only: bool, path_log: str) -> bool:
    env =   os.environ.copy()
    env['COLLAB_RANDOM_STATE']  =   str(seed)
    env['PYTHONPATH']           =   root + os.pathsep + env.get('PYTHONPATH', '')

    for script, label, is_data_step in PIPELINE_STEPS:
        if models_only and is_data_step:
            continue
        log_and_print(path_log, f"[semente {seed}] {label}...", "step")
        result  =   subprocess.run(
            [sys.executable, os.path.join(root, COLLAB_DIR, script)],
            env=env, capture_output=True, text=True, timeout=7200
        )
        if result.returncode != 0:
            log_and_print(path_log, f"[semente {seed}] {label} FALHOU:\n{result.stderr[-2000:]}", "error")
            return False
    return True


def aggregate(results_by_seed: dict) -> dict:
    """{semente: {modelo: {métrica: valor}}} -> {modelo: {métrica: {'mean':, 'std':, 'n':}}}"""
    models  =   set()
    for per_model in results_by_seed.values():
        models.update(m for m, r in per_model.items() if isinstance(r, dict) and 'error' not in r)

    summary =   {}
    for model in sorted(models):
        metrics =   {}
        for seed_results in results_by_seed.values():
            r   =   seed_results.get(model)
            if not isinstance(r, dict) or 'error' in r:
                continue
            for metric, value in r.items():
                if isinstance(value, (int, float)):
                    metrics.setdefault(metric, []).append(float(value))
        summary[model]  =   {
            metric: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 'n': len(v)}
            for metric, v in metrics.items()
        }
    return summary


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    os.makedirs(cfg.dir_info_collaborative, exist_ok=True)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    if getattr(cfg, 'final_fit', False):
        log_and_print(path_log, "final_fit ativo: o multi-seed não faz sentido neste modo.", "error")
        sys.exit(1)

    root        =   get_project_root_dir()

    #  argumentos da linha de comandos > config.ini > valores por omissão
    args            =   sys.argv[1:]
    cli_seeds       =   [int(a) for a in args if a.lstrip('-').isdigit()]
    cfg_seeds, cfg_models_only  =   read_config_settings(root)

    seeds           =   cli_seeds or cfg_seeds or [42, 43, 44, 45, 46]
    if '--models-only' in args:
        models_only =   True
    elif cfg_models_only is not None:
        models_only =   cfg_models_only
    else:
        models_only =   False
    origin  =   "argumentos" if cli_seeds else ("config.ini" if cfg_seeds else "valores por omissão")
    log_and_print(path_log, f"Multi-seed: sementes {seeds} (origem: {origin}) | models_only={models_only}", "info")

    #   models_only = True não repete o processamento/split: precisa dos ficheiros já gerados
    if models_only:
        required    =   [cfg.path_06_collaborative_train_csv_file, cfg.path_06_collaborative_test_csv_file,
                         cfg.path_06_collaborative_processed_data_csv_file,
                         cfg.path_06_collaborative_user_mapping, cfg.path_06_collaborative_item_mapping]
        missing     =   [f for f in required if not os.path.exists(f)]
        if missing:
            log_and_print(
                path_log,
                "multi_seed_models_only = true mas faltam ficheiros do processamento/split:\n  " + "\n  ".join(missing) +
                "\nDefina multi_seed_models_only = false (repete processamento e split em cada semente) "
                "ou corra primeiro o action_1.",
                "error"
            )
            sys.exit(1)
    out_dir     =   os.path.join(os.path.dirname(cfg.path_06_collaborative_models_comparison_json_file), 'multi_seed')
    os.makedirs(out_dir, exist_ok=True)

    log_and_print(path_log, "MULTI-SEED", "title")
    start   =   datetime.now()

    results_by_seed =   {}
    for seed in seeds:
        if not run_seed(root, seed, models_only, path_log):
            continue
        source  =   cfg.path_06_collaborative_models_comparison_json_file
        if os.path.exists(source):
            target  =   os.path.join(out_dir, f'comparison_seed_{seed}.json')
            shutil.copyfile(source, target)
            with open(source, 'r', encoding='utf-8') as f:
                results_by_seed[seed]   =   json.load(f)

            #   Também guardar o relatório (ranking, lift) e os pesos do ensemble desta semente,
            #   que seriam sobrescritos pela semente seguinte.
            seed_dir    =   os.path.join(out_dir, f'seed_{seed}')
            os.makedirs(seed_dir, exist_ok=True)
            extra_files =   [os.path.join(os.path.dirname(source), 'comparison_report.json'),
                             os.path.join(cfg.dir_06_collaborative_ensemble, 'ensemble_weights.json')]
            for extra in extra_files:
                if os.path.exists(extra):
                    shutil.copyfile(extra, os.path.join(seed_dir, os.path.basename(extra)))

    if not results_by_seed:
        log_and_print(path_log, "Nenhuma semente concluída com sucesso", "error")
        sys.exit(1)

    summary =   aggregate(results_by_seed)

    #   Valores de cada semente: JSON ('per_seed') e CSV em formato longo
    per_seed_rows   =   []
    for seed_value, per_model in results_by_seed.items():
        for model, metrics in per_model.items():
            if not isinstance(metrics, dict) or 'error' in metrics:
                continue
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    per_seed_rows.append({'seed': seed_value, 'model': model, 'metric': metric, 'value': float(value)})

    with open(os.path.join(out_dir, 'multi_seed_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'seeds': list(results_by_seed.keys()), 'summary': summary, 'per_seed': results_by_seed},
                  f, indent=4, ensure_ascii=False)

    #   Tabela (média ± desvio) em CSV e no log
    metrics_to_show =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k', 'mrr',
                         'coverage@k', 'diversity@k', 'novelty@k']
    rows    =   []
    for model, metrics in summary.items():
        row =   {'model': model}
        for metric in metrics_to_show:
            if metric in metrics:
                row[metric] =   f"{metrics[metric]['mean']:.4f} ± {metrics[metric]['std']:.4f}"
        rows.append(row)

    import pandas as pd
    table   =   pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, 'multi_seed_table.csv'), index=False)
    pd.DataFrame(per_seed_rows).to_csv(os.path.join(out_dir, 'multi_seed_per_seed.csv'), index=False)
    log_and_print(path_log, f"\n=== MÉDIA ± DESVIO ({len(results_by_seed)} sementes) ===\n{table.to_string(index=False)}", "info")
    log_and_print(path_log, f"Concluído em {datetime.now() - start}. Resultados em {out_dir}", "success")


if __name__ == "__main__":
    main()
