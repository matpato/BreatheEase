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

# ************************************************************************************* #
# ***********************************   IMPORT      *********************************** #
# ************************************************************************************* #
# ------------------------------------   PACOTES   ------------------------------------ #
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Any, Optional
import json
import os
import logging

from utils.u0_system.utils_0_1_prints import log_and_print

logger = logging.getLogger(__name__)

class RecommenderVisualizer:
    def __init__(self, config):
        self.config = config
        self.path_log = config.path_log
        plt.style.use('seaborn-v0_8-darkgrid')
        
    def plot_similarity_distribution(self, recommendations_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Distribuição das similaridades"""
        if recommendations_df.empty:
            message = "DataFrame de recomendações vazio. Não é possível gerar gráfico de distribuição."
            log_and_print(self.path_log, message, "warning")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histograma
        axes[0].hist(recommendations_df['Similaridade'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0].axvline(recommendations_df['Similaridade'].mean(), color='red', linestyle='--', 
                        label=f'Média: {recommendations_df["Similaridade"].mean():.3f}')
        axes[0].set_xlabel('Similaridade')
        axes[0].set_ylabel('Frequência')
        axes[0].set_title('Distribuição das Similaridades')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Boxplot por artigo alvo (limitado a 10 artigos para legibilidade)
        sample_df = recommendations_df.head(100)  # Limitar para visualização
        unique_targets = sample_df['ID_Alvo'].unique()
        
        if len(unique_targets) <= 10 and len(unique_targets) > 1:
            boxplot_data = []
            boxplot_labels = []
            for target in unique_targets:
                target_similarities = sample_df[sample_df['ID_Alvo'] == target]['Similaridade'].values
                if len(target_similarities) > 0:
                    boxplot_data.append(target_similarities)
                    boxplot_labels.append(str(target)[:8] + '...')
            
            if boxplot_data:
                axes[1].boxplot(boxplot_data, labels=boxplot_labels)
                axes[1].set_xlabel('ID do Artigo Alvo')
                axes[1].set_ylabel('Similaridade')
                axes[1].set_title('Distribuição de Similaridade por Artigo Alvo')
                axes[1].tick_params(axis='x', rotation=45)
            else:
                axes[1].text(0.5, 0.5, 'Dados insuficientes para boxplot', ha='center', va='center')
                axes[1].set_title('Boxplot não disponível')
        else:
            axes[1].text(0.5, 0.5, 'Muitos artigos para exibir\nou dados insuficientes', 
                        ha='center', va='center')
            axes[1].set_title('Boxplot não disponível')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            message = f"Gráfico de distribuição salvo em: {save_path}"
            log_and_print(self.path_log, message, "info")
        plt.close()  # Fechar a figura para liberar memória
        
    def plot_metrics_dashboard(self, metrics_file: str, save_path: Optional[str] = None) -> None:
        """Dashboard com métricas principais"""
        if not os.path.exists(metrics_file):
            message = f"Arquivo de métricas não encontrado: {metrics_file}"
            log_and_print(self.path_log, message, "error")
            return
        
        try:
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        except Exception as e:
            message = f"Erro ao carregar métricas: {str(e)}"
            log_and_print(self.path_log, message, "error")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Similaridade vs Diversidade (scatter)
        similarities = []
        diversities = []
        labels = []
        for eval_item in metrics['target_evaluations']:
            if eval_item['metrics'] and 'mean_similarity' in eval_item['metrics'] and 'diversity' in eval_item['metrics']:
                similarities.append(eval_item['metrics']['mean_similarity'])
                diversities.append(eval_item['metrics']['diversity'])
                labels.append(eval_item['target_article']['ID'])
        
        if similarities and diversities:
            scatter = axes[0,0].scatter(similarities, diversities, c=similarities, cmap='viridis', s=100, alpha=0.7)
            axes[0,0].set_xlabel('Similaridade Média')
            axes[0,0].set_ylabel('Diversidade')
            axes[0,0].set_title('Similaridade vs Diversidade por Artigo')
            plt.colorbar(scatter, ax=axes[0,0])
            
            # Adicionar labels para outliers
            for i, (x, y, label) in enumerate(zip(similarities, diversities, labels)):
                if x > 0.2 or y > 0.8:  # Destacar valores altos
                    axes[0,0].annotate(label[:8], (x, y), xytext=(5,5), textcoords='offset points')
        else:
            axes[0,0].text(0.5, 0.5, 'Dados insuficientes', ha='center', va='center')
            axes[0,0].set_title('Similaridade vs Diversidade')
        
        # 2. Taxa de sucesso por categoria
        success_data = []
        for eval_item in metrics['target_evaluations']:
            has_recommendations = bool(eval_item['metrics'] and eval_item['metrics'].get('mean_similarity', 0) > 0)
            success_data.append(has_recommendations)
        
        success_rate = sum(success_data) / len(success_data) if success_data else 0
        axes[0,1].pie([success_rate, 1-success_rate], labels=['Com Recomendações', 'Sem Recomendações'], 
                     autopct='%1.1f%%', colors=['#4CAF50', '#F44336'], startangle=90)
        axes[0,1].set_title(f'Taxa de Sucesso: {success_rate*100:.1f}%')
        
        # 3. Distribuição temporal (se houver datas)
        dates = []
        for eval_item in metrics['target_evaluations']:
            date = eval_item['target_article'].get('Data de Publicação', '')
            if date and str(date) != 'NaN' and str(date) != 'nan':
                try:
                    dates.append(pd.to_datetime(date, errors='coerce'))
                except:
                    pass
        
        if dates:
            valid_dates = [d for d in dates if pd.notna(d)]
            if valid_dates:
                axes[0,2].hist(valid_dates, bins=12, alpha=0.7, color='orange', edgecolor='black')
                axes[0,2].set_xlabel('Ano de Publicação')
                axes[0,2].set_ylabel('Número de Artigos')
                axes[0,2].set_title('Distribuição Temporal dos Artigos Alvo')
                axes[0,2].tick_params(axis='x', rotation=45)
            else:
                axes[0,2].text(0.5, 0.5, 'Sem datas válidas', ha='center', va='center')
                axes[0,2].set_title('Distribuição Temporal')
        else:
            axes[0,2].text(0.5, 0.5, 'Sem dados de data', ha='center', va='center')
            axes[0,2].set_title('Distribuição Temporal')
        
        # 4. Métricas do sistema (bar chart)
        sys_metrics = metrics['system_metrics']
        metric_names = ['mean_similarity', 'success_rate', 'diversity']
        metric_values = [sys_metrics.get(m, 0) for m in metric_names]
        metric_labels = ['Similaridade', 'Taxa Sucesso', 'Diversidade']
        
        bars = axes[1,0].bar(metric_labels, metric_values, color=['blue', 'green', 'orange'], alpha=0.7)
        axes[1,0].set_ylabel('Valor')
        axes[1,0].set_title('Métricas do Sistema')
        axes[1,0].set_ylim(0, 1)
        
        # Adicionar valores nas barras
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            axes[1,0].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                         f'{val:.3f}', ha='center', va='bottom')
        
        # 5. Comparação com recomendações combinadas (se existir)
        if 'combined_metrics' in metrics:
            combined_sim = metrics['combined_metrics'].get('mean_similarity', 0)
            combined_div = metrics['combined_metrics'].get('diversity', 0)
            
            x = ['Individual', 'Combinado']
            y_sim = [sys_metrics.get('mean_similarity', 0), combined_sim]
            y_div = [sys_metrics.get('diversity', 0), combined_div]
            
            x_pos = np.arange(len(x))
            width = 0.35
            
            axes[1,1].bar(x_pos - width/2, y_sim, width, label='Similaridade', color='blue', alpha=0.7)
            axes[1,1].bar(x_pos + width/2, y_div, width, label='Diversidade', color='green', alpha=0.7)
            axes[1,1].set_xlabel('Tipo de Recomendação')
            axes[1,1].set_ylabel('Valor')
            axes[1,1].set_title('Comparação: Individual vs Combinado')
            axes[1,1].set_xticks(x_pos)
            axes[1,1].set_xticklabels(x)
            axes[1,1].legend()
        else:
            axes[1,1].text(0.5, 0.5, 'Sem métricas combinadas', ha='center', va='center')
            axes[1,1].set_title('Comparação Individual vs Combinado')
        
        # 6. Top 5 artigos por similaridade média
        target_metrics = []
        for eval_item in metrics['target_evaluations']:
            if eval_item['metrics'] and 'mean_similarity' in eval_item['metrics']:
                target_metrics.append({
                    'id': eval_item['target_article']['ID'][:10],
                    'similarity': eval_item['metrics']['mean_similarity']
                })
        
        if target_metrics:
            # Ordenar por similaridade e pegar top 5
            target_metrics.sort(key=lambda x: x['similarity'], reverse=True)
            top_5 = target_metrics[:5]
            
            ids = [item['id'] for item in top_5]
            sims = [item['similarity'] for item in top_5]
            
            bars = axes[1,2].barh(ids, sims, color='purple', alpha=0.7)
            axes[1,2].set_xlabel('Similaridade Média')
            axes[1,2].set_title('Top 5 Artigos por Similaridade')
            
            # Adicionar valores nas barras
            for bar, val in zip(bars, sims):
                width = bar.get_width()
                axes[1,2].text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                             f'{val:.3f}', ha='left', va='center')
        else:
            axes[1,2].text(0.5, 0.5, 'Sem dados de similaridade', ha='center', va='center')
            axes[1,2].set_title('Top Artigos por Similaridade')
        
        plt.suptitle(f'Dashboard de Avaliação - {metrics.get("evaluation_date", "")}', fontsize=16, y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            message = f"Dashboard de métricas salvo em: {save_path}"
            log_and_print(self.path_log, message, "info")
        plt.close()  # Fechar a figura para liberar memória
        
    def plot_recommendation_network(self, recommendations_df: pd.DataFrame, top_n_targets: int = 5, 
                                    save_path: Optional[str] = None) -> None:
        """Rede de artigos alvo e recomendações"""
        if recommendations_df.empty:
            message = "DataFrame de recomendações vazio. Não é possível gerar rede."
            log_and_print(self.path_log, message, "warning")
            return
        
        G = nx.Graph()
        
        # Limitar para visualização
        sample_targets = recommendations_df['ID_Alvo'].unique()[:top_n_targets]
        sample_df = recommendations_df[recommendations_df['ID_Alvo'].isin(sample_targets)]
        
        if sample_df.empty:
            message = "Dados insuficientes para gerar rede."
            log_and_print(self.path_log, message, "warning")
            return
        
        # Adicionar nós e arestas
        for _, row in sample_df.iterrows():
            G.add_node(row['ID_Alvo'], type='target', title=row['Titulo_Alvo'][:30] if pd.notna(row['Titulo_Alvo']) else str(row['ID_Alvo']))
            G.add_node(row['ID_Recomendacao'], type='recommendation', 
                      title=row['Titulo_Recomendacao'][:30] if pd.notna(row['Titulo_Recomendacao']) else str(row['ID_Recomendacao']))
            G.add_edge(row['ID_Alvo'], row['ID_Recomendacao'], 
                      weight=row['Similaridade'])
        
        if len(G.nodes()) == 0:
            message = "Nenhum nó adicionado à rede."
            log_and_print(self.path_log, message, "warning")
            return
        
        # Layout
        try:
            pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
        except:
            pos = nx.random_layout(G)
        
        # Cores por tipo
        node_colors = ['red' if G.nodes[n]['type'] == 'target' else 'blue' for n in G.nodes()]
        node_sizes = [500 if G.nodes[n]['type'] == 'target' else 300 for n in G.nodes()]
        
        plt.figure(figsize=(12, 10))
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.8)
        nx.draw_networkx_edges(G, pos, alpha=0.5, width=1, edge_color='gray')
        
        # Labels
        labels = {n: G.nodes[n]['title'] for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        plt.title(f'Rede de Recomendações (Top {min(top_n_targets, len(sample_targets))} Artigos Alvo)', fontsize=14)
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            message = f"Rede de recomendações salva em: {save_path}"
            log_and_print(self.path_log, message, "info")
        plt.close()  # Fechar a figura para liberar memória