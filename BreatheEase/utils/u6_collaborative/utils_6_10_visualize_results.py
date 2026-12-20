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

import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from typing import Dict
import numpy as np
import warnings

#   Suprimir avisos do Matplotlib
warnings.filterwarnings("ignore")

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import get_model_dir, sanitize_for_json

COMPARISON_METRICS  =   ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'map@k', 'mrr',
                         'coverage@k', 'diversity@k', 'novelty@k', 'serendipity@k']


class ResultsVisualizer:
    """
        Visualizador de resultados.

        Alterações face à versão anterior:
            - Suporta qualquer número de modelos (BPR, WMF, CDAE, baselines, Ensemble): a largura
              das barras ajusta-se ao número de modelos.
            - Os ficheiros de cada modelo são procurados com get_model_dir (o ensemble tem
              diretoria própria).
            - O eixo Y deixa de estar fixo em [0, 1] (precisões de ~0.02 ficavam ilegíveis).
            - O sumário JSON é serializável (tipos numpy / NaN tratados).
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        self.vis_dir = self.cfg.dir_06_collaborative_visualizations
        os.makedirs(self.vis_dir, exist_ok=True)

    """
        Gráfico comparativo entre modelos (barras agrupadas por métrica)
    """
    def plot_model_comparison(self, comparison_results: Dict):
        valid_models = {k: v for k, v in comparison_results.items() if isinstance(v, dict) and "error" not in v}

        if not valid_models:
            log_and_print(self.cfg.path_log, "Não há modelos válidos para comparação", "error")
            return

        metrics = [m for m in COMPARISON_METRICS if any(m in v for v in valid_models.values())]
        models  = list(valid_models.keys())

        x       = np.arange(len(metrics))
        width   = 0.8 / max(len(models), 1)

        fig, ax = plt.subplots(figsize=(16, 8))
        for i, model in enumerate(models):
            values = [valid_models[model].get(metric, 0) for metric in metrics]
            ax.bar(x + i * width, values, width, label=model)

        ax.set_xlabel('Métricas')
        ax.set_ylabel('Scores')
        ax.set_title('Comparação de Modelos por Métrica')
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.legend()

        fig.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, 'model_comparison.png'), dpi=300)
        plt.close()

    """
        Cria um relatório de visualização abrangente para um modelo
    """
    def create_comprehensive_report(self, model_type: str = 'BPR'):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, f"Criando relatório de visualização para {model_type}...", "normal")

        results         = self.load_evaluation_results(model_type)
        popularity_df   = self.load_popularity_data()
        recommendations = self.load_recommendations(model_type)

        if "error" in results:
            log_and_print(path_log, f"Não é possível criar relatório para {model_type}: {results['error']}", "error")
            return None

        self.plot_evaluation_metrics(results, model_type)
        self.plot_popularity_distribution(popularity_df)
        rec_counts_df = self.plot_recommendation_analysis(recommendations, model_type)

        summary = {
            'evaluation_metrics': results,
            'popular_items_count': len(popularity_df),
            'total_recommendations': sum(len(recs) for recs in recommendations.values()) if recommendations else 0,
            'unique_items_recommended': len(rec_counts_df) if not rec_counts_df.empty else 0,
            'most_recommended_item': rec_counts_df.iloc[0].to_dict() if not rec_counts_df.empty else {}
        }

        with open(os.path.join(self.vis_dir, f'summary_report_{model_type.lower()}.json'), 'w', encoding='utf-8') as f:
            json.dump(sanitize_for_json(summary), f, indent=4, ensure_ascii=False)

        log_and_print(path_log, f"Visualizações guardadas em {self.vis_dir} para o modelo {model_type}", "info")
        return summary

    """
        Carrega resultados de avaliação de ficheiro JSON
    """
    def load_evaluation_results(self, model_type: str = None) -> Dict:
        path_log    =   self.cfg.path_log
        if model_type:
            results_path = os.path.join(get_model_dir(self.cfg, model_type), 'evaluation_results.json')
        else:
            results_path = self.cfg.path_06_collaborative_models_results_json_file

        try:
            with open(results_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            log_and_print(path_log, f"Ficheiro de resultados não encontrado: {results_path}", "error")
            return {"error": "Ficheiro não encontrado"}
        except json.JSONDecodeError:
            log_and_print(path_log, f"Erro ao decodificar JSON: {results_path}", "error")
            return {"error": "JSON inválido"}

    """
        Carrega dados de popularidade de itens
    """
    def load_popularity_data(self) -> pd.DataFrame:
        return pd.read_csv(self.cfg.path_06_collaborative_popularity_csv_file)

    """
        Carrega recomendações de ficheiro JSON
    """
    def load_recommendations(self, model_type: str = None) -> Dict:
        path_log    =   self.cfg.path_log
        if model_type:
            recs_path = os.path.join(get_model_dir(self.cfg, model_type), 'recommendations.json')
        else:
            recs_path = self.cfg.path_06_collaborative_recommendations_json_file

        try:
            with open(recs_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            log_and_print(path_log, f"Ficheiro de recomendações não encontrado: {recs_path}", "error")
            return {}
        except json.JSONDecodeError:
            log_and_print(path_log, f"Erro ao decodificar JSON: {recs_path}", "error")
            return {}

    """
        Gráfico de métricas de avaliação
    """
    def plot_evaluation_metrics(self, results: Dict, model_type: str = 'BPR'):
        if "error" in results:
            log_and_print(self.cfg.path_log, f"Não é possível criar gráfico para {model_type}: {results['error']}", "error")
            return

        metrics = [k for k in results.keys() if k.endswith('@k') and isinstance(results[k], (int, float))]
        values  = [results[k] for k in metrics]

        plt.figure(figsize=(14, 6))
        bars = plt.bar(metrics, values, color=plt.cm.tab20(np.linspace(0, 1, max(len(metrics), 1))))
        plt.title(f'Métricas de Avaliação - {model_type}', fontsize=16, fontweight='bold')
        plt.ylabel('Score', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, max(max(values, default=0) * 1.15, 0.05))

        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f'evaluation_metrics_{model_type.lower()}.png'), dpi=300)
        plt.close()

    """
        Gráfico de distribuição de popularidade
    """
    def plot_popularity_distribution(self, popularity_df: pd.DataFrame):
        plt.figure(figsize=(12, 6))

        top_20 = popularity_df.head(20)

        plt.subplot(1, 2, 1)
        plt.barh(range(len(top_20)), top_20['popularity_score'], color='skyblue')
        plt.yticks(range(len(top_20)), top_20['item'])
        plt.xlabel('Score de Popularidade (nº de utilizadores)')
        plt.title('Top 20 Itens Mais Populares')

        plt.subplot(1, 2, 2)
        plt.hist(popularity_df['popularity_score'], bins=50, color='lightcoral', alpha=0.7)
        plt.xlabel('Score de Popularidade')
        plt.ylabel('Frequência')
        plt.title('Distribuição de Popularidade')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, 'popularity_distribution.png'), dpi=300)
        plt.close()

    """
        Analisa e cria gráfico de padrões de recomendação
    """
    def plot_recommendation_analysis(self, recommendations: Dict, model_type: str = 'BPR'):
        if not recommendations:
            log_and_print(self.cfg.path_log, f"Não há recomendações para {model_type}", "error")
            return pd.DataFrame()

        item_counts = {}
        for user_recs in recommendations.values():
            for rec in user_recs:
                item_id = rec['item_id']
                item_counts[item_id] = item_counts.get(item_id, 0) + 1

        rec_counts_df = pd.DataFrame(list(item_counts.items()), columns=['item', 'recommendation_count'])
        rec_counts_df = rec_counts_df.sort_values('recommendation_count', ascending=False)

        plt.figure(figsize=(12, 8))
        top_15 = rec_counts_df.head(15)

        plt.barh(range(len(top_15)), top_15['recommendation_count'], color='lightseagreen')
        plt.yticks(range(len(top_15)), top_15['item'])
        plt.xlabel('Contagem de Recomendações')
        plt.title(f'Top 15 Itens Mais Recomendados - {model_type}')

        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f'recommendation_analysis_{model_type.lower()}.png'), dpi=300)
        plt.close()

        return rec_counts_df


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    visualizer = ResultsVisualizer(cfg)

    model_types =   ['BPR', 'WMF', 'CDAE', 'MostPop', 'ItemKNN', 'Random', 'Ensemble']

    comparison_path = cfg.path_06_collaborative_models_comparison_json_file
    if os.path.exists(comparison_path):
        with open(comparison_path, 'r', encoding='utf-8') as f:
            comparison_results = json.load(f)
        visualizer.plot_model_comparison(comparison_results)
        model_types =   [m for m in model_types if m in comparison_results] or model_types

    for model_type in model_types:
        if not os.path.exists(os.path.join(get_model_dir(cfg, model_type), 'recommendations.json')):
            log_and_print(path_log, f"{model_type}: sem recommendations.json (modelo sem passo de recomendação), relatório individual ignorado", "info")
            continue
        summary = visualizer.create_comprehensive_report(model_type)
        if summary:
            log_and_print(path_log, f"\nSumário para {model_type}:\n{json.dumps(sanitize_for_json(summary), indent=2)}", "info")


if __name__ == "__main__":
    main()
