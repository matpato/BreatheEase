#########################################################################################
#                                                                                       #
#   @author:    Fábio Rainho                                                            #
#   @email:     a45330@alunos.isel.pt                                                   #
#   @date:      23 MAR 2025                                                             #
#   @version:   1.0                                                                     #
#                                                                                       #
#   ISEL                                                                                #
#                                                                                       #
#                                                                                       #
#########################################################################################

# ************************************************************************************* #
# ***********************************   IMPORT      *********************************** #
# ************************************************************************************* #
# ------------------------------------   PACOTES   ------------------------------------ #
import pandas as pd
import numpy as np
import logging
from configparser import ConfigParser
import os
import json
from datetime import datetime
import sys
import fcntl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import textwrap
import psutil
import time
import random

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

from utils.u5_contentbased.utils_5_0_helpers import PerformanceMonitor, setup_logging, RecommendationCache, save_recommendations, save_metrics
#, , , , 
from utils.u5_contentbased.utils_5_1_loader import DataLoader
from utils.u5_contentbased.utils_5_2_text_processor import TextProcessor
from utils.u5_contentbased.utils_5_3_content_based import ContentBasedRecommender
from utils.u5_contentbased.utils_5_4_evaluator import RecommenderEvaluator


"""
    Objetivo:
        Garante que apenas uma instância do script é executada por vez
"""
def check_single_instance():

    lock_file = '/tmp/recommender.lock'
    
    try:
        lock_file_handle = open(lock_file, 'w')
        fcntl.flock(lock_file_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_file_handle
    except (IOError, BlockingIOError):
        print("Outra instância do sistema já está em execução. Saindo.")
        sys.exit(1)

"""
    Objetivo:
        Calcula a diversidade entre as recomendações de um artigo específico
"""
def calculate_diversity(recommendations, df, path_log=None):
    if len(recommendations) <= 1:
        return 0
    
    try:
        #   Extrair textos das recomendações
        rec_texts   =   []

        for rec in recommendations:
            #   Encontrar o artigo completo no DataFrame
            matching_articles   =   df[df['Título'] == rec['Título']]
            if not matching_articles.empty:
                rec_texts.append(matching_articles.iloc[0]['texto_combinado'])
        
        if len(rec_texts) <= 1:
            return 0
            
        #   Calcular similaridade entre os textos recomendados
        vectorizer          =   TfidfVectorizer(max_features=1000)
        tfidf_matrix        =   vectorizer.fit_transform(rec_texts)
        similarity_matrix   =   cosine_similarity(tfidf_matrix)
        
        #   A diversidade é 1 - similaridade média (excluindo diagonal)
        np.fill_diagonal(similarity_matrix, 0)
        non_zero_elements   =   similarity_matrix[similarity_matrix > 0]
        
        if len(non_zero_elements) > 0:
            mean_similarity =   np.mean(non_zero_elements)
            return 1 - mean_similarity
        else:
            return 1  # Máxima diversidade se não houver similaridade
            
    except Exception as e:
        message =   f"Erro ao calcular diversidade: {str(e)}"
        if path_log is None:
            logging.debug(message)
        else:
            log_and_print(path_log, message, "error")        
        return 0

"""
    Objetivo:
        Imprime texto com quebra de linha para evitar cortes, respeitando palavras 
"""
def print_wrapped(text, width=80, indent=0, path_log=None):
    wrapper = textwrap.TextWrapper(
        width=width, 
        break_long_words=False, 
        break_on_hyphens=False,
        subsequent_indent=' ' * indent
    )
    wrapped_text = wrapper.fill(text)

    if path_log is None:
        print(wrapped_text)
    else:
        log_and_print(path_log, wrapped_text, "normal")


"""
    Obejetivo:
        Gera recomendações combinadas para múltiplos artigos alvo

"""
def generate_combined_recommendations(recommender, df, target_articles, top_k):
    #   Encontrar informações completas dos artigos alvo
    target_articles_info    =   []
    combined_text           =   ""
    
    for target_article in target_articles:
        target_article_info =   None
        for _, row in df.iterrows():
            if target_article.lower() in row['Título'].lower():
                target_article_info = {
                    'ID': row['ID'],
                    'Título': row['Título'],
                    'Autores': row.get('Autores (com e-mails)', ''),
                    'Data de Publicação': row.get('Data de Publicação', ''),
                    'texto_combinado': row.get('texto_combinado', '')
                }
                target_articles_info.append(target_article_info)
                combined_text += " " + row.get('texto_combinado', '')
                break
    
    if not target_articles_info:
        return None, None
    
    #   Criar um documento combinado temporário
    combined_id         =   "COMBINED_" + datetime.now().strftime("%Y%m%d%H%M%S")
    combined_title      =   "Perfil Combinado de Múltiplos Artigos"
    combined_authors    =   "Sistema de Recomendação"
    combined_date       =   datetime.now().strftime("%Y-%m-%d")
    
    #   Criar DataFrame temporário com o documento combinado
    temp_df         =   df.copy()
    combined_row    =   {
        'ID': combined_id,
        'Título': combined_title,
        'Autores (com e-mails)': combined_authors,
        'Data de Publicação': combined_date,
        'texto_combinado': combined_text
    }
    temp_df         =   pd.concat([temp_df, pd.DataFrame([combined_row])], ignore_index=True)
    
    #   Treinar modelo com documento combinado
    recommender.train(temp_df)
    
    #   Gerar recomendações para o documento combinado
    recommendations =   recommender.recommend(combined_title, top_k=top_k)
    
    #   Preparar dados para retorno
    combined_info   =   {
        'ID_Alvo_Combinado': combined_id,
        'Titulo_Alvo_Combinado': combined_title,
        'Artigos_Originais': target_articles_info,
        'Data_Geracao': datetime.now().isoformat()
    }
    
    return combined_info, recommendations

"""
    Objetivo:
        Retorna o uso de memória em MB
"""
def get_memory_usage():
    process =   psutil.Process(os.getpid())
    #   Em MB
    return process.memory_info().rss / 1024 / 1024  

"""
    Objetivo:
        Seleciona os artigos alvo com base na configuração
"""
def get_target_articles(config, df, logger):
    target_source   =   config.target_source
    path_log        =   config.path_log

    #   Inicializar target_articles com valor padrão
    target_articles =   config.target_articles
    
    if target_source == 'config':
        #   Modo config: usar artigos do config.ini
        # target_articles_str =   config.target_articles
        # target_articles = [article.strip() for article in target_articles_str.split(',')]
        
        message =   f"Usando artigos alvo do config.ini: {target_articles}"
        log_and_print(path_log, message, "info")
        # logger.info(message)
        
    elif target_source == 'random':
        # Modo aleatório: selecionar artigos aleatórios do dataset
        random_count        =   config.random_target_count
        available_titles    =   df['Título'].dropna().unique().tolist()
        
        if len(available_titles) < random_count:
            random_count    =   len(available_titles)
            message =   f"Apenas {random_count} artigos disponíveis para seleção aleatória"
            # logger.warning(message)
            log_and_print(path_log, message, "warning")
        
        target_articles =   random.sample(available_titles, random_count)
        message =   f"Selecionados {random_count} artigos aleatórios: {target_articles}"
        # logger.info(message)
        log_and_print(path_log, message, "info")
        
    elif target_source == 'input':
        #   Modo interativo: pedir artigos ao utilizador
        log_and_print(path_log, "MODO INTERATIVO - INSERÇÃO DE ARTIGOS ALVO", "info")
        log_and_print(path_log, "Por favor, insira os títulos dos artigos alvo (separados por vírgula):", "normal")
        
        try:
            #   Verificar se estamos em um terminal interativo
            if not sys.stdin.isatty():
                log_and_print(path_log, "Não é possível read do terminal", "error")
                raise IOError("Não é possível read do terminal")
            
            user_input  =   input().strip()
            if not user_input:
                log_and_print(path_log, "Nenhum input fornecido", "error")
                raise ValueError("Nenhum input fornecido")
                
            target_articles =   [article.strip() for article in user_input.split(',') if article.strip()]
            message =   f"Artigos inseridos pelo utilizador: {target_articles}"
            # logger.info(message)
            log_and_print(path_log, message, "info")
        except (IOError, ValueError) as e:
            message =   f"Erro ao ler input do usuário: {e}. Usando artigos padrão do config.ini."
            # logger.warning(message)
            log_and_print(path_log, message, "error")
            target_articles =   config.target_articles        
    else:
        message =   f"Modo de seleção '{target_source}' inválido. Usando modo 'config'."
        # logger.warning(message)
        log_and_print(path_log, message, "warning")
        target_articles =   config.target_articles

    return target_articles

"""
    Objetivo:
        Função principal do sistema de recomendação com filtragem
            baseado em conteudo
"""
def main():
    start   =   datetime.now()

    #   Verificar instância única
    lock_handle =   check_single_instance()

    #   Obter configurações
    cfg =   MyConfiguration.get_instance(ProjectPhase.CONTENTBASED)

    #   Criar diretoria de logs
    os.makedirs(cfg.dir_info_contentbased, exist_ok=True)

    #   Obter caminho para o ficheiro log
    cfg.set_path_log_and_init(cfg.path_log_contentbased_1_main, start)
    path_log    =   cfg.path_log

    log_and_print(path_log, "FASE 05 CONTENTBASED - Sistema de Recomendação baseado em Conteúdo", "title")
        
    cfg.set_timestamp(start)
    #   Inicializar monitor de desempenho
    perf_monitor    =   PerformanceMonitor()
    perf_monitor.start_timer()
    
    try:
        #   Configuração de logging
        setup_logging(cfg, "INFO")
        logger  =   logging.getLogger(__name__)

        log_and_print(path_log, "Iniciando Sistema de Recomendação", "action")

        #   Inicializar cache e limpar cache expirado
        cache   =   RecommendationCache(cfg)
        cache.clean_expired_cache()

        use_cache       =   cfg.use_cache
        use_parallel    =   cfg.use_parallel
        
        #   Carregar dados
        log_and_print(path_log, "Carregando Dados", "step")
        data_loader =   DataLoader(cfg)
        df          =   data_loader.load_data()
        perf_monitor.record_time("data_loading")
        perf_monitor.record_memory(get_memory_usage())

        #   Pré-processamento de texto
        log_and_print(path_log, "Pré-Processando Dados", "step")
        text_processor  =   TextProcessor(cfg)
        if use_parallel:
            try:
                df = text_processor.prepare_text_data_parallel(df)
                message =   "Pré-processamento paralelo concluído com sucesso"
                # logger.info(message)
                log_and_print(path_log, message, "success")
            except Exception as e:
                message =   f"Erro no processamento paralelo: {e}. Voltando para processamento sequencial."
                # logger.error(message)^
                log_and_print(path_log, message, "error")
                df      =   text_processor.prepare_text_data(df)
        else:
            df = text_processor.prepare_text_data(df)
        perf_monitor.record_time("text_preprocessing")
        perf_monitor.record_memory(get_memory_usage())

        #   Iniciando modelo
        # log_and_print(path_log, "Iniciando Modelo", "step")
        recommender =   ContentBasedRecommender(cfg)
        
        #   Treinar modelo
        # logger.info("Treinando modelo...")
        log_and_print(path_log, "Treinando modelo", "step")
        recommender.train(df)
        perf_monitor.record_time("model_training")
        perf_monitor.record_memory(get_memory_usage())

        #   Obter artigos alvo com base na configuração

        # target_articles = get_target_articles(cfg, df, logger)
        target_articles             =   get_target_articles(cfg, df, logger)
        top_k                       =   cfg.top_k
        combined_recommendations    =   cfg.combined_recommendations
        
        #   Listas para armazenar resultados
        all_recommendations_data    =   []
        target_evaluations          =   []

        log_and_print(path_log, "Gerando Recomendações", "step")

        #   Processar cada artigo alvo
        for target_article in target_articles:
            #   Encontrar informações completas do artigo alvo
            target_article_info =   None
            for _, row in df.iterrows():
                if target_article.lower() in row['Título'].lower():
                    target_article_info =   {
                        'ID_Alvo': row['ID'],
                        'Titulo_Alvo': row['Título'],
                        'Autores_Alvo': row.get('Autores (com e-mails)', ''),
                        'Data_Publicacao_Alvo': row.get('Data de Publicação', '')
                    }
                    break

            if target_article_info is None:
                target_article_info =   {
                    'ID_Alvo': 'N/A',
                    'Titulo_Alvo': target_article,
                    'Autores_Alvo': 'N/A',
                    'Data_Publicacao_Alvo': 'N/A'
                }

            #   Verificar cache antes de gerar recomendações
            config_params   =   {
                "min_df": cfg.min_df,
                "max_df": cfg.max_df,
                "ngram_range": cfg.ngram_range,
                "max_features": cfg.max_features
            }
            cached_recommendations  =   None 

            if use_cache:
                cached_recommendations  =   cache.get_cached_recommendations(
                    target_article, top_k, config_params
                )

            if cached_recommendations:
                message =   f"Usando recomendações em cache para: {target_article}"
                # logger.info(message)
                log_and_print(path_log, message, "normal")
                recommendations =   cached_recommendations
                perf_monitor.cache_hit()
            else:
                #   Gerar recomendações
                message =   f"Gerando recomendações para: {target_article}"
                # logger.info(message)
                log_and_print(path_log, message, "info")
                recommendations =   recommender.recommend(target_article, top_k=top_k)
                
                # Salvar no cache
                if use_cache and recommendations:
                    cache.save_to_cache(recommendations, target_article, top_k, config_params)
                    perf_monitor.cache_miss()

            perf_monitor.record_time(f"recommendation_generation_{target_article}")
            perf_monitor.record_memory(get_memory_usage())

            #   Preparar dados para CSV unificado
            for rec in recommendations:
                rec_data = {
                    **target_article_info,
                    'ID_Recomendacao': rec['ID'],
                    'Titulo_Recomendacao': rec['Título'],
                    'Autores_Recomendacao': rec.get('Autores (com e-mails)', ''),
                    'Data_Publicacao_Recomendacao': rec.get('Data de Publicação', ''),
                    'Similaridade': rec.get('Similaridade', 0),
                    'Data_Geracao': datetime.now().isoformat()
                }
                all_recommendations_data.append(rec_data)

            #   Calcular métricas específicas para este artigo alvo
            target_specific_metrics = {}
            if recommendations:
                similarities = [rec.get('Similaridade', 0) for rec in recommendations]
                target_specific_metrics['mean_similarity'] = np.mean(similarities)
                target_specific_metrics['diversity'] = calculate_diversity(recommendations, df)
            
            #   Adicionar à lista de avaliações
            target_evaluations.append({
                'target_article': {
                    'ID': target_article_info['ID_Alvo'],
                    'Título': target_article_info['Titulo_Alvo'],
                    'Autores': target_article_info['Autores_Alvo'],
                    'Data de Publicação': target_article_info['Data_Publicacao_Alvo']
                },
                'metrics': target_specific_metrics
            })

            #   Exibir recomendações no console com formatação melhorada
            log_and_print(path_log, f"Recomendações para:", "normal")
            print_wrapped(target_article_info['Titulo_Alvo'], indent=2)
            log_and_print(path_log, f"ID: {target_article_info['ID_Alvo']}", "normal")
            for i, rec in enumerate(recommendations, 1):
                log_and_print(path_log, f"{i}.", "normal")
                print_wrapped(rec['Título'], indent=3)
                log_and_print(path_log, f"   Similaridade: {rec.get('Similaridade', 'N/A'):.4f}", "normal")
                # log_and_print(path_log, "", "normal")
            
        #   Salvar todas as recomendações com carimbo temporal
        recommendations_file    =   save_recommendations(all_recommendations_data, cfg)
        perf_monitor.record_time("saving_recommendations")
        perf_monitor.record_memory(get_memory_usage())

        #   Avaliar modelo (métricas do sistema)
        # logger.info("Avaliando modelo...")
        log_and_print(path_log, "Avaliando Modelo", "step")
        evaluator       =   RecommenderEvaluator(cfg)
        system_metrics  =   evaluator.evaluate(recommender, df)
        perf_monitor.record_time("model_evaluation")
        perf_monitor.record_memory(get_memory_usage())

        #   Preparar métricas completas
        complete_metrics = {
            'evaluation_date': datetime.now().isoformat(),
            'system_metrics': system_metrics,
            'target_evaluations': target_evaluations,
            'recommendations_file': recommendations_file
        }

        #   Salvar métricas com carimbo temporal
        metrics_file = save_metrics(complete_metrics, cfg)
        perf_monitor.record_memory(get_memory_usage())

        #   Exibir métricas do sistema no console
        log_and_print(path_log, "Exibindo Métricas do Sistema", "step")
        report = f"""
            Similaridade Média: {system_metrics.get('mean_similarity', 0):.4f}
            Taxa de Sucesso: {system_metrics.get('success_rate', 0):.2%}
            Testes Realizados: {system_metrics.get('total_tests', 0)}
            Testes Bem-sucedidos: {system_metrics.get('successful_tests', 0)}
            Diversidade: {system_metrics.get('diversity', 0):.4f}
        """
        log_and_print(path_log, report, "info")

        #   Exibir métricas por artigo alvo
        log_and_print(path_log, "Exibindo Métricas por Artigo", "step")
        
        for evaluation in target_evaluations:
            target  =   evaluation['target_article']
            metrics =   evaluation['metrics']
            log_and_print(path_log, "Artigo:", "normal")
            print_wrapped(target['Título'], indent=2)
            log_and_print(path_log, f"ID: {target['ID']}", "normal")
            log_and_print(path_log, f"Similaridade Média: {metrics.get('mean_similarity', 0):.4f}", "normal")
            log_and_print(path_log, f"Diversidade: {metrics.get('diversity', 0):.4f}", "normal")
            log_and_print(path_log, "-" * 40, "normal")

        #   Gerar recomendações combinadas se configurado
        if combined_recommendations and len(target_articles) > 1:
            message =   "Gerando Recomendações para Artigos Combinados"
            # logger.info(message)
            log_and_print(path_log, message, "step")

            combined_info, combined_recommendations = generate_combined_recommendations(
                recommender, df, target_articles, top_k
            )

            if combined_recommendations:
                #   Preparar dados para CSV combinado
                combined_recommendations_data   =   []
                for rec in combined_recommendations:
                    rec_data    =   {
                        'ID_Alvo_Combinado': combined_info['ID_Alvo_Combinado'],
                        'Titulo_Alvo_Combinado': combined_info['Titulo_Alvo_Combinado'],
                        'ID_Recomendacao': rec['ID'],
                        'Titulo_Recomendacao': rec['Título'],
                        'Autores_Recomendacao': rec.get('Autores (com e-mails)', ''),
                        'Data_Publicacao_Recomendacao': rec.get('Data de Publicação', ''),
                        'Similaridade': rec.get('Similaridade', 0),
                        'Data_Geracao': datetime.now().isoformat()
                    }
                    combined_recommendations_data.append(rec_data)

                #   Salvar recomendações combinadas com carimbo temporal
                combined_file   =   save_recommendations(combined_recommendations_data, cfg, "combined")
                perf_monitor.record_time("saving_combined_recommendations")
                perf_monitor.record_memory(get_memory_usage())    

                #   Calcular métricas para recomendações combinadas
                combined_metrics    =   {}
                if combined_recommendations:
                    similarities    =   [rec.get('Similaridade', 0) for rec in combined_recommendations]
                    combined_metrics['mean_similarity'] =   np.mean(similarities)
                    combined_metrics['diversity']       =   calculate_diversity(combined_recommendations, df)
                
                #   Preparar métricas combinadas
                combined_metrics_info   =   {
                    'combined_info': combined_info,
                    'metrics': combined_metrics,
                    'generated_at': datetime.now().isoformat(),
                    'combined_file': combined_file
                }

                #   Guardar métricas combinadas com carimbo temporal
                save_metrics(combined_metrics_info, cfg, "combined")

                # Exibir recomendações combinadas no terminal
                log_and_print(path_log, "Exibindo Recomendações Combinadas", "step")
                log_and_print(path_log, "Perfil combinado criado a partir dos artigos:", "info")
                for article in combined_info['Artigos_Originais']:
                    message =   f"  - {article['Título']} (ID: {article['ID']})"
                    log_and_print(path_log, message, "info")
                
                log_and_print(path_log, "Recomendações para o perfil combinado:", "normal")
                for i, rec in enumerate(combined_recommendations, 1):
                    log_and_print(path_log, f"{i}.", "normal")
                    print_wrapped(rec['Título'], indent=3)
                    log_and_print(path_log, f"   Similaridade: {rec.get('Similaridade', 'N/A'):.4f}", "normal")
                    # log_and_print(path_log, "", "normal")

        #   Guardar relatório de desempenho com carimbo temporal
        perf_monitor.save_performance_report(cfg)

        #   Guardar metadados
        metadata = (
            f"Run: python action_1_recommend_cbf.py\n"
            f"Date: {datetime.now()}\n"
            f"Duration: {datetime.now() - start}\n"
        )
        message =   "Processo concluído com sucesso!"
        # logger.info(message)
        log_and_print(path_log, message, "success")

        #   Guardar Metadados
        log_close(path_log, metadata)

    except Exception as e:
        message =   f"Erro no processo: {str(e)}"
        # logger.error(message)
        log_and_print(path_log, message, "error")

        #   Salvar relatório de desempenho mesmo em caso de erro
        perf_monitor.save_performance_report(cfg)
        raise e
    finally:
        #   Liberar lock
        if lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)
            lock_handle.close()
            try:
                os.remove('/tmp/recommender.lock')
            except:
                pass

    







if __name__ == "__main__":
    main()