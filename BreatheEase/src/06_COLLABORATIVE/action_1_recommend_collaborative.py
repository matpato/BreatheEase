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

import subprocess
import sys
import os
from datetime import datetime
import shutil
import json

from utils.u0_system.utils_0_1_prints import print_line_error, log_and_print, log_close
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

#   Nº máximo de backups mantidos (os mais antigos são apagados)
MAX_BACKUPS =   5

"""
    Objetivo:
        Valida se os dados de entrada existem
"""
def validate_input_data(cfg):
    input_file  =   cfg.path_06_collaborative_interactions_csv_file
    path_log    =   cfg.path_log

    if not os.path.exists(input_file):
        message1    =   f"ERRO: Ficheiro de dados não encontrado: {input_file}"
        log_and_print(path_log, message1, "error")
        message2    =   "Por favor, gere o dataset de interações (fase anterior) e verifique o caminho no config.ini"
        log_and_print(path_log, message2, "info")
        return False

    message =   f"Ficheiro de dados encontrado: {input_file}"
    log_and_print(path_log, message, "success")

    size_mb =   os.path.getsize(input_file) / (1024 * 1024)
    message =   f"  Tamanho do ficheiro: {size_mb:.2f} MB"
    log_and_print(path_log, message, "info")

    return True

"""
    Objetivo:
        Cria e verifica diretorias necessários
"""
def setup_directories(cfg):
    models_dir  =   os.path.dirname(cfg.path_06_collaborative_model)

    output_dirs = [
        os.path.dirname(cfg.path_06_collaborative_processed_data_csv_file),
        models_dir,
        os.path.join(models_dir, "BPR"),
        os.path.join(models_dir, "WMF"),
        os.path.join(models_dir, "CDAE"),
        os.path.join(models_dir, "MostPop"),
        os.path.join(models_dir, "Random"),
        os.path.join(models_dir, "ItemKNN"),
        os.path.dirname(cfg.path_06_collaborative_user_mapping),
        cfg.dir_06_collaborative_visualizations,
        cfg.dir_06_collaborative_ensemble,
        cfg.dir_06_collaborative_backup
    ]

    log_and_print(cfg.path_log, "A configurar diretorias...", "normal")
    for dir_path in output_dirs:
        os.makedirs(dir_path, exist_ok=True)
        log_and_print(cfg.path_log, f"  Diretoria configurada: {dir_path}", "success")

    return output_dirs

"""
    Objetivo:
        Faz backup dos resultados anteriores (ignora os modelos .h5, que são grandes e
        recriáveis) e mantém apenas os últimos MAX_BACKUPS backups.
"""
def backup_previous_results(cfg):
    timestamp_str   =   cfg.timestamp.strftime('%Y%m%d_%H%M%S')
    backup_root     =   cfg.dir_06_collaborative_backup
    backup_dir      =   os.path.join(backup_root, f"backup_{timestamp_str}")
    data_dir        =   os.path.dirname(cfg.path_06_collaborative_processed_data_csv_file)
    path_log        =   cfg.path_log

    if os.path.exists(data_dir):
        try:
            shutil.copytree(data_dir, backup_dir, ignore=shutil.ignore_patterns('*.h5'))
            log_and_print(path_log, f"Backup criado em: {backup_dir}", "success")
        except Exception as e:
            log_and_print(path_log, f"Não foi possível criar backup: {str(e)}", "error")
            return

        #   Limpar backups antigos
        try:
            backups =   sorted(d for d in os.listdir(backup_root) if d.startswith("backup_"))
            for old in backups[:-MAX_BACKUPS]:
                shutil.rmtree(os.path.join(backup_root, old), ignore_errors=True)
                log_and_print(path_log, f"Backup antigo removido: {old}", "info")
        except Exception as e:
            log_and_print(path_log, f"Não foi possível limpar backups antigos: {str(e)}", "warning")

"""
    Objetivo:
        Executa um script Python e trata erros com melhor logging
"""
def run_script(cfg, script_name, description, args=None):
    log_and_print(cfg.path_log, f"{description}", "step")
    log_and_print(cfg.path_log, f"{datetime.now()}", "info")

    try:
        cmd =   [sys.executable, script_name]
        if args:
            if isinstance(args, list):
                cmd.extend(args)
            else:
                cmd.extend(args.split())

        result  =   subprocess.run(
            cmd, capture_output=True, text=True,
            check=True, timeout=7200
        )   #   2h timeout

        if result.stdout:
            log_and_print(cfg.path_log, f"Output: {result.stdout}", "info")
        if result.stderr:
            #   O TensorFlow escreve mensagens informativas em stderr
            log_and_print(cfg.path_log, f"Stderr: {result.stderr}", "info")

        log_and_print(cfg.path_log, f"{datetime.now()} - Concluído: {description}", "success")
        return True

    except subprocess.TimeoutExpired:
        log_and_print(cfg.path_log, f"Timeout ao executar {script_name} após 2 horas", "error")
        return False
    except subprocess.CalledProcessError as e:
        log_and_print(cfg.path_log, f"ERRO ao executar {script_name}: {e}", "error")
        if e.stdout:
            log_and_print(cfg.path_log, f"Output padrão: {e.stdout}", "info")
        if e.stderr:
            log_and_print(cfg.path_log, f"Output de erro: {e.stderr}", "info")
        return False
    except Exception as e:
        log_and_print(cfg.path_log, f"ERRO inesperado ao executar {script_name}: {str(e)}", "error")
        return False

"""
    Objetivo:
        Gera relatório final do pipeline.
        O melhor modelo vem do comparator (ranking médio nas métricas de exatidão).
"""
def generate_final_report(cfg):
    log_and_print(cfg.path_log, "A GERAR RELATÓRIO FINAL", "step")

    try:
        if getattr(cfg, 'final_fit', False):
            log_and_print(cfg.path_log, "final_fit ativo: modelos treinados com todos os dados (sem métricas de avaliação).", "warning")

        comparison_file =   cfg.path_06_collaborative_models_comparison_json_file
        if os.path.exists(comparison_file):
            with open(comparison_file, 'r', encoding='utf-8') as f:
                comparison_results = json.load(f)

            log_and_print(cfg.path_log, "RESUMO DOS RESULTADOS:", "info")

            key_metrics =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k']
            for model, results in comparison_results.items():
                if isinstance(results, dict) and 'error' not in results:
                    log_and_print(cfg.path_log, f"> Modelo {model}:", "info")
                    for metric in key_metrics:
                        if metric in results:
                            log_and_print(cfg.path_log, f"   {metric}: {results[metric]:.4f}", "info")

            report_file =   os.path.join(os.path.dirname(comparison_file), 'comparison_report.json')
            if os.path.exists(report_file):
                with open(report_file, 'r', encoding='utf-8') as f:
                    report  =   json.load(f)

                best    =   report.get('overall_best')
                if best:
                    log_and_print(cfg.path_log, f"\n MELHOR MODELO GERAL (ranking médio de exatidão): {best}", "info")
                    log_and_print(cfg.path_log, f"   Ranking médio: {report.get('mean_rank_accuracy')}", "info")
                if report.get('best_non_baseline'):
                    log_and_print(cfg.path_log, f"   Melhor modelo não-baseline: {report['best_non_baseline']}", "info")
                lift    =   report.get('lift_vs_mostpop', {})
                for model, values in lift.items():
                    if values.get('precision@k') is not None:
                        log_and_print(cfg.path_log, f"   Lift precision@k vs MostPop - {model}: {values['precision@k']:.2f}x", "info")

        log_and_print(cfg.path_log, f"\n FICHEIROS GERADOS:", "info")

        for name, path in cfg.files:
            if os.path.exists(path):
                size_mb = os.path.getsize(path) / (1024 * 1024)
                log_and_print(cfg.path_log, f"{name}: {path} ({size_mb:.2f} MB)", "success")
            else:
                log_and_print(cfg.path_log, f"{name}: {path} (não encontrado)", "error")

        vis_dir =   cfg.dir_06_collaborative_visualizations
        if os.path.exists(vis_dir):
            vis_files   =   [f for f in os.listdir(vis_dir) if f.endswith('.png')]
            log_and_print(cfg.path_log, f"\nVISUALIZAÇÕES CRIADAS: {len(vis_files)} gráficos", "info")

    except Exception as e:
        log_and_print(cfg.path_log, f"Erro ao gerar relatório final: {str(e)}", "error")


"""
    Objetivo:
        Função principal do sistema de recomendação com filtragem colaborativa
"""
def main():
    start   =   datetime.now()

    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    os.makedirs(cfg.dir_info_collaborative, exist_ok=True)

    cfg.set_path_log_and_init(cfg.path_log_collaborative_1_main, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 06 COLLABORATIVE - Sistema de Recomendação com Filtragem Colaborativa", "title")

    cfg.set_timestamp(start)
    log_and_print(path_log, f"Data e hora de início: {start}", "info")
    log_and_print(path_log, f"random_state: {cfg.random_state} | final_fit: {getattr(cfg, 'final_fit', False)}", "info")

    if not validate_input_data(cfg):
        sys.exit(1)

    setup_directories(cfg)
    backup_previous_results(cfg)

    scripts =   cfg.scripts

    success_count   =   0
    total_scripts   =   len(scripts)

    for i, script_info in enumerate(scripts, 1):
        log_and_print(path_log, f"Progresso: {i}/{total_scripts} scripts", "info")

        if len(script_info) == 2:
            script, description =   script_info
            args                =   None
        else:
            script, description, args   =   script_info

        success =   run_script(cfg, script, description, args)
        if success:
            success_count += 1
            log_and_print(path_log, f"Sucesso em realizar {description}", "success")
        else:
            log_and_print(path_log, f"{description} - FALHOU", "error")

            #   Para alguns scripts críticos, é necessário parar o pipeline
            critical_scripts = [
                "Processamento de Dados",
                "Divisão Treino-Teste Temporal"
            ]
            if description in critical_scripts:
                log_and_print(path_log, f"PIPELINE INTERROMPIDO por Falha crítica em '{description}'", "error")
                log_and_print(path_log, "Este script é essencial para o funcionamento do sistema.", "info")
                sys.exit(1)
            else:
                log_and_print(path_log, f"Continuando apesar da falha em '{description}'...", "warning")

    generate_final_report(cfg)

    failed  =   total_scripts - success_count
    log_and_print(path_log, "RESUMO DA EXECUÇÃO", "step")
    log_and_print(path_log, f"Scripts executados com sucesso: {success_count}/{total_scripts}", "success")
    log_and_print(path_log, f"Scripts com falhas: {failed}/{total_scripts}", "error" if failed else "info")
    duration    =   datetime.now() - start
    log_and_print(path_log, f"Tempo total: {duration}", "info")

    if success_count == total_scripts:
        log_and_print(path_log, "PIPELINE CONCLUÍDO COM SUCESSO TOTAL!", "success")
    elif success_count >= total_scripts * 0.8:
        log_and_print(path_log, "PIPELINE CONCLUÍDO COM SUCESSO PARCIAL!\nA maioria dos componentes foi executada correctamente.", "info")
    else:
        log_and_print(path_log, "PIPELINE CONCLUÍDO COM MÚLTIPLAS FALHAS!\nVerifique os logs para identificar problemas.", "info")

    log_and_print(path_log, f"Os resultados estão disponíveis em: {os.path.dirname(cfg.path_06_collaborative_test_csv_file)}", "info")
    log_and_print(path_log, f"Visualizações estão em: {cfg.dir_06_collaborative_visualizations}", "info")

    metadata    =   (
        f"Run: python action_1_recommend_collaborative.py\n"
        f"Date: {datetime.now()}\n"
        f"Duration: {duration}\n"
    )
    log_and_print(path_log, "Processo concluído com sucesso!", "success")

    log_close(path_log, metadata)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print_line_error(f"Pipeline interrompido pelo utilizador às {datetime.now()}")
        sys.exit(1)
    except Exception as e:
        print_line_error(f"ERRO CRÍTICO NO PIPELINE: {str(e)}")
        sys.exit(1)
