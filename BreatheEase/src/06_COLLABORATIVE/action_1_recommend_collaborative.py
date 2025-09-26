import subprocess
import sys
import os
from datetime import datetime
import shutil
import json

from utils.u0_system.utils_0_1_prints import print_line_error, log_and_print, log_close
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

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
        message2    =   "Por favor, coloque o dataset no diretório data/input/ com o nome dataset.csv"
        log_and_print(path_log, message2, "info")
        return False

    message =   f"Ficheiro de dados encontrado: {input_file}"
    log_and_print(path_log, message, "success")
    
    #   Verificar tamanho do ficheiro
    size_mb =   os.path.getsize(input_file) / (1024 * 1024)
    message =   f"  Tamanho do ficheiro: {size_mb:.2f} MB"
    log_and_print(path_log, message, "info")
    
    return True

"""
    Objetivo:
        Cria e verifica diretórios necessários
"""
def setup_directories(cfg):
    models_dir  =   os.path.dirname(cfg.path_06_collaborative_model)

    output_dirs = [
        #   data/results/06_collaborative/
        os.path.dirname(cfg.path_06_collaborative_processed_data_csv_file),
        #   data/results/06_collaborative/models
        models_dir,
        #   data/results/06_collaborative/models/BPR
        os.path.join(models_dir, "BPR"),
        #   data/results/06_collaborative/models/WMF
        os.path.join(models_dir, "WMF"),
        #   data/results/06_collaborative/models/CDAE
        os.path.join(models_dir, "CDAE"),
        #   data/results/06_collaborative/mapping
        os.path.dirname(cfg.path_06_collaborative_user_mapping),
        #   data/results/06_collaborative/visualizations
        cfg.dir_06_collaborative_visualizations,
        #   data/results/06_collaborative/ensemble
        cfg.dir_06_collaborative_ensemble,
        #   Diretoria para backups
        cfg.dir_06_collaborative_backup
    ]

    log_and_print(cfg.path_log, "A configurar diretorias...", "normal")    
    for dir_path in output_dirs:
        os.makedirs(dir_path, exist_ok=True)
        log_and_print(cfg.path_log, f"  Diretoria configurada: {dir_path}", "success")
    
    return output_dirs

"""
    Objetivo:
        Faz backup dos resultados anteriores se existirem
"""
def backup_previous_results(cfg):
    timestamp_str   =   cfg.timestamp.strftime('%Y%m%d_%H%M%S')
    backup_dir      =   os.path.join(cfg.dir_06_collaborative_backup, f"backup_{timestamp_str}")
    data_dir        =   os.path.dirname(cfg.path_06_collaborative_processed_data_csv_file)
    path_log        =   cfg.path_log
    
    if os.path.exists(data_dir):
        try:
            shutil.copytree(data_dir, backup_dir)
            message =   f"Backup criado em: {backup_dir}"
            log_and_print(path_log, message, "success")
        except Exception as e:
            message =   f"Não foi possível criar backup: {str(e)}"
            log_and_print(path_log, message, "error")

"""
    Objetivo:
        Executa um script Python e trata erros com melhor logging
"""
def run_script(cfg, script_name, description, args=None):
    # message =   f"{datetime.now()} - {description}"
    message =   f"{description}"
    log_and_print(cfg.path_log, message, "step")
    message =   f"{datetime.now()}"
    log_and_print(cfg.path_log, message, "info")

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
            message =   f"Output: {result.stdout}"
            log_and_print(cfg.path_log, message, "info")
        if result.stderr:
            message =   f"Avisos: {result.stderr}"
            log_and_print(cfg.path_log, message, "warning")

        message =   f"{datetime.now()} - Concluído: {description}"
        log_and_print(cfg.path_log, message, "success")

        return True
        
    except subprocess.TimeoutExpired:
        message =   f"Timeout ao executar {script_name} após 2 horas"
        log_and_print(cfg.path_log, message, "error")
        return False
    except subprocess.CalledProcessError as e:
        message =   f"ERRO ao executar {script_name}: {e}"
        log_and_print(cfg.path_log, message, "error")
        if e.stdout:
            message =   f"Output padrão: {e.stdout}"
            log_and_print(cfg.path_log, message, "info")
        if e.stderr:
            message =   f"Output de erro: {e.stderr}"
            log_and_print(cfg.path_log, message, "info")
        return False
    except Exception as e:
        message =   f"ERRO inesperado ao executar {script_name}: {str(e)}"
        log_and_print(cfg.path_log, message, "error")
        return False

"""
    Objetivo:
        Gera relatório final do pipeline
"""
def generate_final_report(cfg):
    log_and_print(cfg.path_log, "A GERAR RELATÓRIO FINAL", "step")
    
    try:
        #   Carregar resultados da comparação
        comparison_file =   cfg.path_06_collaborative_models_comparison_json_file
        if os.path.exists(comparison_file):
            with open(comparison_file, 'r') as f:
                comparison_results = json.load(f)
            
            log_and_print(cfg.path_log, "RESUMO DOS RESULTADOS:", "info")
            
            for model, results in comparison_results.items():
                if isinstance(results, dict) and 'error' not in results:
                    log_and_print(cfg.path_log, f"> Modelo {model}:", "info")
                    key_metrics =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k']
                    for metric in key_metrics:
                        if metric in results:
                            log_and_print(cfg.path_log, f"   {metric}: {results[metric]:.4f}", "info")
            
            #   Determinar melhor modelo
            scores  =   {}
            for model, results in comparison_results.items():
                if isinstance(results, dict) and 'error' not in results:
                    score   =   0
                    for metric in ['precision@k', 'recall@k', 'ndcg@k']:
                        #   Peso duplo para métricas principais
                        score += results.get(metric, 0) * 2  
                    for metric in ['hit_ratio@k', 'coverage@k']:
                        #   Peso normal
                        score += results.get(metric, 0)  
                    scores[model] = score
            
            if scores:
                best_model  =   max(scores, key=scores.get)
                log_and_print(cfg.path_log, f"\n MELHOR MODELO GERAL: {best_model}", "info")
                log_and_print(cfg.path_log, f"   Score ponderado: {scores[best_model]:.4f}", "info")
        
        #   Verificar ficheiros gerados
        log_and_print(cfg.path_log, f"\n FICHEIROS GERADOS:", "info")

        important_files =   cfg.files
        
        for name, path in important_files:
            if os.path.exists(path):
                size_mb = os.path.getsize(path) / (1024 * 1024)
                log_and_print(cfg.path_log, f"{name}: {path} ({size_mb:.2f} MB)", "success")
            else:
                log_and_print(cfg.path_log, f"{name}: {path} (não encontrado)", "error")
        
        #   Estatísticas finais
        vis_dir =   cfg.dir_06_collaborative_visualizations
        if os.path.exists(vis_dir):
            vis_files   =   [f for f in os.listdir(vis_dir) if f.endswith('.png')]
            message     =   f"\nVISUALIZAÇÕES CRIADAS: {len(vis_files)} gráficos"
            log_and_print(cfg.path_log, message, "info")
        
    except Exception as e:
        message =   f"Erro ao gerar relatório final: {str(e)}"
        log_and_print(cfg.path_log, message, "error")


"""
    Objetivo:
        Função principal do sistema de recomendação com filtragem colaborativa
"""
def main():
    start   =   datetime.now()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_collaborative, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_collaborative_1_main, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 06 COLLABORATIVE - Sistema de Recomendação com Filtragem COlaborativa", "title")
        
    cfg.set_timestamp(start)
    log_and_print(path_log, f"Data e hora de início: {start}", "info")

    # Validações iniciais
    if not validate_input_data(cfg):
        sys.exit(1)
    
    #   Configurar ambiente
    setup_directories(cfg)
    backup_previous_results(cfg)

    #   Definir pipeline de execução
    scripts = cfg.scripts
    
    #   Executar pipeline
    success_count   =   0
    total_scripts   =   len(scripts)

    for i, script_info in enumerate(scripts, 1):
        message =   f"Progresso: {i}/{total_scripts} scripts"
        log_and_print(path_log, message, "info")

        if len(script_info) == 2:
            script, description =   script_info
            args                =   None
        else:
            script, description, args   =   script_info

        success =   run_script(cfg, script, description, args)
        if success:
            success_count += 1
            message =   f"Sucesso em realizar {description}"
            log_and_print(path_log, message, "success")
        else:
            message =   f"{description} - FALHOU"
            log_and_print(path_log, message, "error")

            #   Para alguns scripts críticos, é necessário parar o pipeline
            critical_scripts = [
                "Processamento de Dados",
                "Divisão Treino-Teste Temporal"
            ]
            if description in critical_scripts:
                message1    =   f"PIPELINE INTERROMPIDO por Falha crítica em '{description}'"
                log_and_print(path_log, message1, "error")
                message2    =   "Este script é essencial para o funcionamento do sistema."
                log_and_print(path_log, message2, "info")
                sys.exit(1)
            else:
                message =   f"Continuando apesar da falha em '{description}'..."
                log_and_print(path_log, message, "warning")

    #   Relatório final
    generate_final_report(cfg)

    #   Resumo da execução
    log_and_print(cfg.path_log, "RESUMO DA EXECUÇÃO", "step")
    message1    =   f"Scripts executados com sucesso: {success_count}/{total_scripts}"
    log_and_print(cfg.path_log, message1, "success")
    message2    =   f"Scripts com falhas: {total_scripts - success_count}/{total_scripts}"
    log_and_print(cfg.path_log, message2, "error")
    message3    =   f"Tempo total: {datetime.now()}"
    log_and_print(cfg.path_log, message3, "info")
    
    if success_count == total_scripts:
        message =   "PIPELINE CONCLUÍDO COM SUCESSO TOTAL!"
        log_and_print(cfg.path_log, message, "success")

    elif success_count >= total_scripts * 0.8:
        message =   "PIPELINE CONCLUÍDO COM SUCESSO PARCIAL!\nA maioria dos componentes foi executada correctamente."
        log_and_print(cfg.path_log, message, "info")

    else:
        message =   "PIPELINE CONCLUÍDO COM MÚLTIPLAS FALHAS!\nVerifique os logs para identificar problemas."
        log_and_print(cfg.path_log, message, "info")
    
    message1    =   f"Os resultados estão disponíveis em: {os.path.dirname(cfg.path_06_collaborative_test_csv_file)}"
    message2    =   f"Visualizações estão em: {cfg.dir_06_collaborative_visualizations}"

    #   Guardar metadados
    metadata    =   (
        f"Run: python action_1_recommend_cbf.py\n"
        f"Date: {datetime.now()}\n"
        f"Duration: {datetime.now() - start}\n"
    )
    message =   "Processo concluído com sucesso!"
    log_and_print(path_log, message, "success")
    
    #   Guardar Metadados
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
