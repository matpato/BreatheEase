import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import configparser
import os
from typing import Dict
import numpy as np
import warnings

# Suprimir avisos do Matplotlib
warnings.filterwarnings("ignore")

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print

class ResultsVisualizer:
    """
        Inicializa o visualizador de resultados
        Args:
            config_path: Caminho para o ficheiro de configuração
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        # Criar diretório de visualizações
        self.vis_dir = self.cfg.dir_06_collaborative_visualizations
        os.makedirs(self.vis_dir, exist_ok=True)

    """
        Cria gráfico comparativo entre modelos
        Args:
            comparison_results: Dicionário com resultados de todos os modelos
    """
    def plot_model_comparison(self, comparison_results: Dict):
        # Filtrar apenas modelos sem erro
        valid_models = {k: v for k, v in comparison_results.items() if "error" not in v}
        
        if not valid_models:
            log_and_print(self.cfg.path_log, "Não há modelos válidos para comparação", "error")
            return
        
        metrics = ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 'coverage@k', 'diversity@k', 'novelty@k']
        models = list(valid_models.keys())
        
        # Preparar dados para o gráfico
        data = {metric: [valid_models[model].get(metric, 0) for model in models] for metric in metrics}
        
        # Criar gráfico de barras agrupadas
        x = np.arange(len(metrics))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 8))
        for i, model in enumerate(models):
            values = [data[metric][i] for metric in metrics]
            ax.bar(x + i*width, values, width, label=model)
        
        ax.set_xlabel('Métricas')
        ax.set_ylabel('Scores')
        ax.set_title('Comparação de Modelos por Métrica')
        ax.set_xticks(x + width)
        ax.set_xticklabels(metrics, rotation=45)
        ax.legend()
        
        fig.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, 'model_comparison.png'), dpi=300)
        plt.close()

    """
        Cria um relatório de visualização abrangente
        
        Args:
            model_type: Tipo de modelo a visualizar
    """
    def create_comprehensive_report(self, model_type: str = 'BPR'):
        path_log    =   self.cfg.path_log
        message =   f"Criando relatório de visualização para {model_type}..."
        log_and_print(path_log, message, "normal")
        
        # Carregar dados
        results = self.load_evaluation_results(model_type)
        popularity_df = self.load_popularity_data()
        recommendations = self.load_recommendations(model_type)
        
        # Verificar se há erro nos resultados
        if "error" in results:
            message =   f"Não é possível criar relatório para {model_type}: {results['error']}"
            log_and_print(path_log, message, "error")
            return None
        
        # Criar visualizações
        self.plot_evaluation_metrics(results, model_type)
        self.plot_popularity_distribution(popularity_df)
        rec_counts_df = self.plot_recommendation_analysis(recommendations, model_type)
        
        # Criar relatório sumário
        summary = {
            'evaluation_metrics': results,
            'popular_items_count': len(popularity_df),
            'total_recommendations': sum(len(recs) for recs in recommendations.values()) if recommendations else 0,
            'unique_items_recommended': len(rec_counts_df) if not rec_counts_df.empty else 0,
            'most_recommended_item': rec_counts_df.iloc[0].to_dict() if not rec_counts_df.empty else {}
        }
        
        # Guardar sumário
        with open(os.path.join(self.vis_dir, f'summary_report_{model_type.lower()}.json'), 'w') as f:
            json.dump(summary, f, indent=4)
        
        message =   f"Visualizações guardadas em {self.vis_dir} para o modelo {model_type}"
        log_and_print(path_log, message, "info")
        return summary

    """
        Carrega resultados de avaliação de ficheiro JSON
        Args:
            model_type: Tipo de modelo ('BPR', 'WMF', 'CDAE') ou None para o padrão  
        Returns:
            Dicionário com resultados de avaliação
        """
    def load_evaluation_results(self, model_type: str = None) -> Dict:
        path_log    =   self.cfg.path_log
        if model_type:
            # Carregar do diretório específico do modelo
            model_dir = os.path.join(self.cfg.dir_06_collaborative_model, model_type)
            results_path = os.path.join(model_dir, 'evaluation_results.json')
        else:
            results_path = self.cfg.path_06_collaborative_models_results_json_file
        
        try:
            with open(results_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            message =   f"Ficheiro de resultados não encontrado: {results_path}"
            log_and_print(path_log, message, "error")
            return {"error": "Ficheiro não encontrado"}
        except json.JSONDecodeError:
            message =   f"Erro ao decodificar JSON: {results_path}"
            log_and_print(path_log, message, "error")
            return {"error": "JSON inválido"}
    
    """
        Carrega dados de popularidade de itens    
        Returns:
            DataFrame com popularidade dos itens
    """
    def load_popularity_data(self) -> pd.DataFrame:
        return pd.read_csv(self.cfg.path_06_collaborative_popularity_csv_file)
    
    """
        Carrega recomendações de ficheiro JSON
        
        Args:
            model_type: Tipo de modelo ('BPR', 'WMF', 'CDAE') ou None para o padrão
            
        Returns:
            Dicionário com recomendações
    """
    def load_recommendations(self, model_type: str = None) -> Dict:
        path_log    =   self.cfg.path_log
        if model_type:
            # Carregar do diretório específico do modelo
            model_dir = os.path.join(self.cfg.dir_06_collaborative_model, model_type)
            recs_path = os.path.join(model_dir, 'recommendations.json')
        else:
            recs_path = self.cfg.path_06_collaborative_recommendations_json_file
        
        try:
            with open(recs_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            message =   f"Ficheiro de recomendações não encontrado: {recs_path}"
            log_and_print(path_log, message, "error")
            return {}
        except json.JSONDecodeError:
            message =   f"Erro ao decodificar JSON: {recs_path}"
            log_and_print(path_log, message, "error")
            return {}

    """
        Gráfico de métricas de avaliação    
        Args:
            results: Dicionário com resultados
            model_type: Tipo de modelo para o título
    """
    def plot_evaluation_metrics(self, results: Dict, model_type: str = 'BPR'):
        # Verificar se há erro nos resultados
        if "error" in results:
            log_and_print(self.cfg.path_log, f"Não é possível criar gráfico para {model_type}: {results['error']}", "error")
            return
        
        # Filtrar apenas métricas de avaliação (ignorar outras chaves)
        metrics = [k for k in results.keys() if k.endswith('@k')]
        values = [results[k] for k in metrics]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(metrics, values, color=['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD'])
        plt.title(f'Métricas de Avaliação - {model_type}', fontsize=16, fontweight='bold')
        plt.ylabel('Score', fontsize=12)
        plt.ylim(0, 1)
        
        # Adicionar valores nas barras
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.vis_dir, f'evaluation_metrics_{model_type.lower()}.png'), dpi=300)
        plt.close()

    """
        Gráfico de distribuição de popularidade
        Args:
            popularity_df: DataFrame com popularidade dos itens
    """
    def plot_popularity_distribution(self, popularity_df: pd.DataFrame):
        plt.figure(figsize=(12, 6))
        
        # Top 20 itens mais populares
        top_20 = popularity_df.head(20)
        
        plt.subplot(1, 2, 1)
        plt.barh(range(len(top_20)), top_20['popularity_score'], color='skyblue')
        plt.yticks(range(len(top_20)), top_20['item'])
        plt.xlabel('Score de Popularidade')
        plt.title('Top 20 Itens Mais Populares')
        
        # Distribuição de popularidade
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
        Args:
            recommendations: Dicionário com recomendações
            model_type: Tipo de modelo para o título
    """
    def plot_recommendation_analysis(self, recommendations: Dict, model_type: str = 'BPR'):
        if not recommendations:
            message = f"Não há recomendações para {model_type}"
            log_and_print(self.cfg.path_log, message, "error")
            return pd.DataFrame()
        
        # Contar quantas vezes cada item é recomendado
        item_counts = {}
        for user_recs in recommendations.values():
            for rec in user_recs:
                item_id = rec['item_id']
                item_counts[item_id] = item_counts.get(item_id, 0) + 1
        
        # Converter para DataFrame и ordenar
        rec_counts_df = pd.DataFrame(list(item_counts.items()), columns=['item', 'recommendation_count'])
        rec_counts_df = rec_counts_df.sort_values('recommendation_count', ascending=False)
        
        # Gráfico de itens mais recomendados
        plt.figure(figsize=(12, 8))
        
        # Top 15 itens mais recomendados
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
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    visualizer = ResultsVisualizer(cfg)

    # Carregar resultados de comparação
    comparison_path = cfg.path_06_collaborative_models_comparison_json_file
    if os.path.exists(comparison_path):
        with open(comparison_path, 'r') as f:
            comparison_results = json.load(f)
        visualizer.plot_model_comparison(comparison_results)
    
    # Criar relatórios para cada modelo
    for model_type in ['BPR', 'WMF', 'CDAE']:
        summary = visualizer.create_comprehensive_report(model_type)
        if summary:
            message =   (
                f"\nSumário para {model_type}:\n"
                f"{json.dumps(summary, indent=2)}"
            )
            log_and_print(path_log, message, "info")



if __name__ == "__main__":
    main()