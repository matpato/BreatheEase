import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple
from collections import defaultdict
import os

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print


class ArticleRecommender:
    """
    Sistema que converte recomendações de entidades em recomendações de artigos
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
        self.articles_df = None
        self.entities_df = None
        self.user_to_articles = None
        
        self.load_data()
    
    def load_data(self):
        """Carrega os datasets necessários"""
        path_log = self.cfg.path_log
        
        # Carregar dataset de artigos
        articles_path = self.cfg.path_01_elt_articles_csv_file
        if os.path.exists(articles_path):
            self.articles_df = pd.read_csv(articles_path)
            log_and_print(path_log, f"Artigos carregados: {len(self.articles_df)}", "success")
        else:
            log_and_print(path_log, f"Dataset de artigos não encontrado: {articles_path}", "error")
            return
        
        # Carregar dataset de entidades-artigos
        entities_path = self.cfg.path_02_ner_entities_csv_file_merpy
        if os.path.exists(entities_path):
            self.entities_df = pd.read_csv(entities_path)
            log_and_print(path_log, f"Entidades carregadas: {len(self.entities_df)}", "success")
        else:
            log_and_print(path_log, f"Dataset de entidades não encontrado: {entities_path}", "error")
            return
        
        # Criar mapeamento utilizador -> artigos (para exclusão)
        self._create_user_article_mapping()
    
    def _create_user_article_mapping(self):
        """Cria mapeamento de utilizadores para os seus artigos"""
        self.user_to_articles = defaultdict(set)
        
        for _, article in self.articles_df.iterrows():
            # Extrair autores (assumindo formato "Nome (email), Nome2 (email2)")
            authors_str = str(article.get('Autores (com e-mails)', ''))
            authors = self._extract_authors(authors_str)
            
            article_id = article.get('ID', '')
            for author in authors:
                self.user_to_articles[author].add(article_id)
    
    def _extract_authors(self, authors_str: str) -> List[str]:
        """Extrai nomes dos autores da string de autores"""
        authors = []
        if pd.isna(authors_str) or authors_str == '':
            return authors
            
        # Split por vírgula e extrair nome antes do parêntesis
        parts = authors_str.split(',')
        for part in parts:
            part = part.strip()
            if '(' in part:
                author_name = part.split('(')[0].strip()
                if author_name:
                    authors.append(author_name)
            else:
                if part:
                    authors.append(part)
        
        return authors
    
    def recommend_articles_for_user(self, user_id: str, entity_recommendations: List[Dict], 
                                   top_k: int = 10) -> List[Dict]:
        """
        Recomenda artigos baseado nas entidades recomendadas para um utilizador
        
        Args:
            user_id: ID do utilizador
            entity_recommendations: Lista de dicts com 'item_id', 'item_name', 'score'
            top_k: Número de artigos a recomendar
        
        Returns:
            Lista de artigos recomendados com scores
        """
        path_log = self.cfg.path_log
        
        if self.entities_df is None or self.articles_df is None:
            log_and_print(path_log, "Dados não carregados correctamente", "error")
            return []
        
        # Calcular scores para artigos
        article_scores = defaultdict(float)
        article_entity_count = defaultdict(int)
        
        for rec in entity_recommendations:
            entity_name = rec['item_name']
            entity_score = rec['score']
            
            # Encontrar artigos que contêm esta entidade
            entity_row = self.entities_df[self.entities_df['Entity'] == entity_name]
            
            if not entity_row.empty:
                articles_str = entity_row.iloc[0]['Articles']
                entity_frequency = entity_row.iloc[0]['Total Frequency']
                
                if pd.notna(articles_str):
                    article_ids = [aid.strip() for aid in str(articles_str).split(',')]
                    
                    for article_id in article_ids:
                        if article_id:
                            # Score combinado: score da entidade * frequência normalizada
                            normalized_freq = min(entity_frequency / 1000.0, 1.0)  # Normalizar frequência
                            combined_score = entity_score * (1 + normalized_freq)
                            
                            article_scores[article_id] += combined_score
                            article_entity_count[article_id] += 1
        
        # Filtrar artigos do mesmo utilizador
        user_articles = self.user_to_articles.get(user_id, set())
        filtered_scores = {aid: score for aid, score in article_scores.items() 
                          if aid not in user_articles}
        
        # Aplicar boost para artigos com mais entidades recomendadas
        for article_id, score in filtered_scores.items():
            entity_diversity_boost = min(article_entity_count[article_id] / 5.0, 1.2)
            filtered_scores[article_id] = score * entity_diversity_boost
        
        # Selecionar top-k artigos
        top_articles = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Construir resultado final
        recommendations = []
        for article_id, score in top_articles:
            article_info = self._get_article_info(article_id)
            if article_info:
                recommendations.append({
                    'article_id': article_id,
                    'title': article_info.get('Título', 'Título não disponível'),
                    'authors': article_info.get('Autores (com e-mails)', 'Autores não disponíveis'),
                    'journal': article_info.get('Jornal', 'Jornal não disponível'),
                    'year': article_info.get('Data de Publicação', 'Data não disponível'),
                    'score': float(score),
                    'entities_count': article_entity_count[article_id],
                    'abstract': article_info.get('Resumo', '')[:200] + '...' if article_info.get('Resumo') else ''
                })
        
        return recommendations
    
    def _get_article_info(self, article_id: str) -> Dict:
        """Obtém informações de um artigo pelo ID"""
        article_row = self.articles_df[self.articles_df['ID'].astype(str) == str(article_id)]
        if not article_row.empty:
            return article_row.iloc[0].to_dict()
        return {}
    
    def generate_all_article_recommendations(self, model_types: List[str] = None) -> Dict:
        """
        Gera recomendações de artigos para todos os utilizadores baseado em todos os modelos
        
        Args:
            model_types: Lista de tipos de modelo ('BPR', 'WMF', 'CDAE', 'ensemble')
        
        Returns:
            Dict com recomendações de artigos por modelo e utilizador
        """
        if model_types is None:
            model_types = ['BPR', 'WMF', 'CDAE', 'ensemble']
        
        all_article_recommendations = {}
        path_log = self.cfg.path_log
        
        for model_type in model_types:
            log_and_print(path_log, f"Processando recomendações de artigos para {model_type}...", "normal")
            
            # Carregar recomendações de entidades
            entity_recs = self._load_entity_recommendations(model_type)
            
            if not entity_recs:
                continue
            
            model_article_recs = {}
            
            for user_id, entity_recommendations in entity_recs.items():
                try:
                    article_recs = self.recommend_articles_for_user(
                        user_id, entity_recommendations, 
                        top_k=self.cfg.recommendation_top_k
                    )
                    model_article_recs[user_id] = article_recs
                except Exception as e:
                    log_and_print(path_log, f"Erro ao processar utilizador {user_id}: {str(e)}", "error")
                    continue
            
            all_article_recommendations[model_type] = model_article_recs
            
            # Guardar recomendações de artigos para este modelo
            self._save_article_recommendations(model_type, model_article_recs)
        
        return all_article_recommendations
    
    def _load_entity_recommendations(self, model_type: str) -> Dict:
        """Carrega recomendações de entidades para um modelo específico"""
        if model_type == 'ensemble':
            recs_path = os.path.join(self.cfg.dir_06_collaborative_ensemble, 'recommendations.json')
        else:
            model_dir = getattr(self.cfg, f'dir_06_collaborative_model_{model_type.lower()}')
            recs_path = os.path.join(model_dir, 'recommendations.json')
        
        try:
            if os.path.exists(recs_path):
                with open(recs_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            log_and_print(self.cfg.path_log, f"Erro ao carregar {recs_path}: {str(e)}", "error")
        
        return {}
    
    def _save_article_recommendations(self, model_type: str, recommendations: Dict):
        """Guarda recomendações de artigos para um modelo"""
        if model_type == 'ensemble':
            output_dir = self.cfg.dir_06_collaborative_ensemble
        else:
            output_dir = getattr(self.cfg, f'dir_06_collaborative_model_{model_type.lower()}')
        
        output_path = os.path.join(output_dir, 'article_recommendations.json')
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(recommendations, f, indent=2, ensure_ascii=False)
            
            log_and_print(self.cfg.path_log, f"Recomendações de artigos guardadas: {output_path}", "success")
        except Exception as e:
            log_and_print(self.cfg.path_log, f"Erro ao guardar {output_path}: {str(e)}", "error")
    
    def generate_recommendations_report(self, user_id: str, model_type: str = 'ensemble'):
        """Gera um relatório detalhado das recomendações para um utilizador"""
        path_log = self.cfg.path_log
        
        # Carregar recomendações de entidades e artigos
        entity_recs = self._load_entity_recommendations(model_type)
        
        if model_type == 'ensemble':
            output_dir = self.cfg.dir_06_collaborative_ensemble
        else:
            output_dir = getattr(self.cfg, f'dir_06_collaborative_model_{model_type.lower()}')
        
        article_recs_path = os.path.join(output_dir, 'article_recommendations.json')
        
        try:
            with open(article_recs_path, 'r', encoding='utf-8') as f:
                article_recs = json.load(f)
        except:
            article_recs = {}
        
        # Gerar relatório
        if user_id in entity_recs and user_id in article_recs:
            log_and_print(path_log, f"\n=== RELATÓRIO DE RECOMENDAÇÕES PARA UTILIZADOR {user_id} ({model_type}) ===", "normal")
            
            log_and_print(path_log, "\nENTIDADES RECOMENDADAS:", "normal")
            for i, entity in enumerate(entity_recs[user_id][:5], 1):
                log_and_print(path_log, f"  {i}. {entity['item_name']} (Score: {entity['score']:.4f})", "normal")
            
            log_and_print(path_log, "\nARTIGOS RECOMENDADOS:", "normal")
            for i, article in enumerate(article_recs[user_id][:5], 1):
                log_and_print(path_log, f"  {i}. {article['title'][:80]}...", "normal")
                log_and_print(path_log, f"     Score: {article['score']:.4f} | Entidades: {article['entities_count']}", "normal")
                log_and_print(path_log, f"     Autores: {article['authors'][:100]}...", "normal")


def main():
    # Carregar configuração
    cfg = MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    
    # Inicializar recomendador de artigos
    article_recommender = ArticleRecommender(cfg)
    
    # Gerar recomendações de artigos para todos os modelos
    all_recommendations = article_recommender.generate_all_article_recommendations()
    
    # Gerar relatório de exemplo
    if all_recommendations:
        # Pegar primeiro utilizador como exemplo
        first_model = list(all_recommendations.keys())[0]
        first_user = list(all_recommendations[first_model].keys())[0]
        
        article_recommender.generate_recommendations_report(first_user, first_model)


if __name__ == "__main__":
    main()