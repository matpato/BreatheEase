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

import pandas as pd
import numpy as np
import re
import os
from typing import Dict, List, Optional, Set

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import get_model_dir, load_json, save_json

#   Colunas candidatas a conter o identificador da entidade (ex: DOID_1234, URI da ontologia)
ENTITY_ID_COLUMNS   =   ['ID', 'Id', 'id', 'Identifier', 'Identifiers', 'Entity ID', 'Entity_ID',
                         'URI', 'URIs', 'URL', 'Ontology ID', 'ontology_id', 'CURIE', 'Code']

DEFAULT_MODEL_TYPES =   ['BPR', 'WMF', 'CDAE', 'MostPop', 'ItemKNN', 'ensemble']


def normalize_text(value) -> str:
    return re.sub(r'\s+', ' ', str(value)).strip().lower()


def normalize_id(value) -> str:
    """DOID:1234 / DOID_1234 / http://.../DOID_1234  ->  DOID_1234"""
    text    =   str(value).strip()
    if '/' in text:
        text    =   text.rsplit('/', 1)[-1]
    if '#' in text:
        text    =   text.rsplit('#', 1)[-1]
    return text.upper().replace(':', '_')


class ArticleRecommender:
    """
        Converte recomendações de entidades em recomendações de artigos.
    """
    LENGTH_NORM_EXPONENT    =   0.5
    DIVERSITY_BOOST_MAX     =   0.2

    def __init__(self, config: MyConfiguration):
        self.cfg    =   config

        self.articles_df    =   None
        self.entities_df    =   None

        self.article_ids    =   []
        self.article_index  =   {}
        self.entity_articles    =   []
        self.entity_by_name =   {}
        self.entity_by_id   =   {}
        self.idf            =   np.zeros(0)
        self.article_n_entities =   np.zeros(0)
        self.user_to_articles   =   {}

        self.match_stats    =   {'entities_matched': 0, 'entities_total': 0}

        self.load_data()

    # ------------------------------------------------------------------ carregamento
    def load_data(self):
        path_log    =   self.cfg.path_log

        articles_path   =   self.cfg.path_01_elt_articles_csv_file
        if not os.path.exists(articles_path):
            log_and_print(path_log, f"Dataset de artigos não encontrado: {articles_path}", "error")
            return
        self.articles_df    =   pd.read_csv(articles_path)
        log_and_print(path_log, f"Artigos carregados: {len(self.articles_df)}", "success")

        entities_path   =   self.cfg.path_02_ner_entities_csv_file_merpy
        if not os.path.exists(entities_path):
            log_and_print(path_log, f"Dataset de entidades não encontrado: {entities_path}", "error")
            return
        self.entities_df    =   pd.read_csv(entities_path)
        log_and_print(path_log, f"Entidades carregadas: {len(self.entities_df)}", "success")

        self._index_articles()
        self._index_entities()
        self._create_user_article_mapping()
        self._load_user_identity_maps()

    def _text_column(self, name: str) -> List[str]:
        if name not in self.articles_df.columns:
            return [''] * len(self.articles_df)
        return self.articles_df[name].fillna('').astype(str).tolist()

    def _index_articles(self):
        df  =   self.articles_df
        self.article_ids    =   df['ID'].astype(str).tolist()
        self.article_index  =   {aid: i for i, aid in enumerate(self.article_ids)}

        self.article_title      =   self._text_column('Título')
        self.article_authors    =   self._text_column('Autores (com e-mails)')
        self.article_journal    =   self._text_column('Jornal')
        self.article_date       =   self._text_column('Data de Publicação')
        self.article_abstract   =   self._text_column('Resumo')

        years   =   pd.Series(self.article_date).str.extract(r'((?:19|20)\d{2})')[0]
        self.article_year   =   years.fillna(0).astype(float).astype(int).to_numpy()

    def _index_entities(self):
        df          =   self.entities_df
        n_articles  =   len(self.article_ids)

        id_columns  =   [c for c in ENTITY_ID_COLUMNS if c in df.columns]
        if id_columns:
            log_and_print(self.cfg.path_log, f"Colunas de ID de entidade usadas na correspondência: {id_columns}", "info")
        else:
            log_and_print(self.cfg.path_log, "CSV de entidades sem coluna de ID reconhecida: correspondência só por nome", "warning")

        self.entity_articles    =   []
        counts_per_article      =   np.zeros(n_articles)
        unknown_ids             =   0

        for row_idx, (_, row) in enumerate(df.iterrows()):
            articles_str    =   row.get('Articles', '')
            indices         =   []
            if pd.notna(articles_str):
                for aid in str(articles_str).split(','):
                    aid =   aid.strip()
                    if not aid:
                        continue
                    idx =   self.article_index.get(aid)
                    if idx is None:
                        unknown_ids +=  1
                    else:
                        indices.append(idx)
            arts    =   np.unique(np.array(indices, dtype=np.int64))
            self.entity_articles.append(arts)
            counts_per_article[arts]    +=  1

            #   Índice por nome (em caso de repetição, fica a entidade com mais artigos)
            name    =   normalize_text(row.get('Entity', ''))
            if name:
                previous    =   self.entity_by_name.get(name)
                if previous is None or len(arts) > len(self.entity_articles[previous]):
                    self.entity_by_name[name]   =   row_idx

            #   Índice por ID
            for column in id_columns:
                value   =   row.get(column)
                if pd.isna(value):
                    continue
                for part in re.split(r'[;|,\s]+', str(value)):
                    if part:
                        self.entity_by_id.setdefault(normalize_id(part), row_idx)

        if unknown_ids:
            log_and_print(self.cfg.path_log, f"{unknown_ids} referências a artigos inexistentes ignoradas", "warning")

        self.article_n_entities =   counts_per_article
        document_frequency  =   np.array([len(a) for a in self.entity_articles], dtype=np.float64)
        self.idf    =   np.log((n_articles + 1.0) / (document_frequency + 1.0)) + 1.0

    # ------------------------------------------------------------------ utilizadores
    @staticmethod
    def _extract_authors(authors_str: str) -> List[tuple]:
        """Devolve [(nome, email)] a partir de 'Nome (email), Nome2 (email2)'."""
        if pd.isna(authors_str) or str(authors_str).strip() == '':
            return []
        text    =   str(authors_str)
        authors =   []
        if '(' in text:
            #   Separa em ')' + ',' para suportar nomes com vírgula ("Apelido, Nome (email)")
            for part in re.split(r'\)\s*,\s*', text):
                name, _, email  =   part.partition('(')
                name    =   name.strip(' ,;')
                email   =   email.strip(' )').lower()
                if name or email:
                    authors.append((name, email))
        else:
            for part in text.split(','):
                if part.strip():
                    authors.append((part.strip(), ''))
        return authors

    def _create_user_article_mapping(self):
        self.user_to_articles   =   {}
        for article_idx, authors_str in enumerate(self.article_authors):
            for name, email in self._extract_authors(authors_str):
                if name:
                    self.user_to_articles.setdefault(normalize_text(name), set()).add(article_idx)
                if '@' in email:
                    self.user_to_articles.setdefault(email, set()).add(article_idx)

    def _user_keys(self, user_id) -> List[str]:
        text    =   str(user_id)
        keys    =   [normalize_text(text)]
        if '(' in text:
            name, _, email  =   text.partition('(')
            keys.append(normalize_text(name))
            if '@' in email:
                keys.append(email.strip(' )').lower())
        if '@' in text and '(' not in text:
            keys.append(text.strip().lower())
        return keys

    def _load_user_identity_maps(self):
        """
            O 'user' do dataset é tipicamente um ID numérico (ex: 26125), que NÃO aparece na lista
            de autores dos artigos. Duas fontes ligam o ID aos artigos do utilizador:
              1. a coluna 'user_name' do dataset processado (nome do autor, ex: "Nome (email)");
              2. o ficheiro user_articles.csv (path_01_elt_user_articles_csv_file), se existir:
                 deteta-se sozinho a coluna com os IDs de utilizador e a(s) coluna(s) com IDs de
                 artigos (uma linha por par ou uma lista separada por vírgulas).
            Ambas as fontes são combinadas em own_articles().
        """
        path_log    =   self.cfg.path_log
        self.user_names =   {}
        self.user_id_to_articles    =   {}

        #   1) user -> user_name (dataset processado)
        processed_path  =   getattr(self.cfg, 'path_06_collaborative_processed_data_csv_file', None)
        if processed_path and os.path.exists(processed_path):
            try:
                pairs   =   pd.read_csv(processed_path, usecols=['user', 'user_name']).dropna().drop_duplicates()
                for uid, name in zip(pairs['user'].astype(str), pairs['user_name'].astype(str)):
                    self.user_names.setdefault(uid, set()).add(name)
            except Exception as e:
                log_and_print(path_log, f"Não foi possível ler user/user_name do dataset processado: {e}", "warning")
        log_and_print(path_log, f"Utilizadores com user_name: {len(self.user_names)}", "info")

        #   2) user_articles.csv (deteção automática de colunas)
        ua_path =   getattr(self.cfg, 'path_01_elt_user_articles_csv_file', None) or os.path.join(
            os.path.dirname(self.cfg.path_01_elt_articles_csv_file), 'user_articles.csv')
        if not os.path.exists(ua_path):
            log_and_print(path_log, f"user_articles.csv não encontrado em {ua_path}: só se usa user_name", "info")
            return
        try:
            ua  =   pd.read_csv(ua_path, dtype=str)
        except Exception as e:
            log_and_print(path_log, f"Não foi possível ler {ua_path}: {e}", "warning")
            return

        known_users =   set(self.user_names.keys())
        user_col, best  =   None, 0.0
        if known_users:
            for col in ua.columns:
                values  =   set(ua[col].dropna().astype(str).str.strip())
                coverage    =   len(values & known_users) / len(known_users)
                if coverage > best:
                    user_col, best  =   col, coverage
        if user_col is None or best < 0.3:
            log_and_print(
                path_log,
                f"user_articles.csv não tem uma coluna com os IDs de utilizador do dataset (colunas: {list(ua.columns)}): "
                f"ficheiro ignorado. A ligação utilizador -> artigos é feita por user_name (ver a % de utilizadores ligados no log).",
                "info"
            )
            return

        article_cols    =   []
        for col in ua.columns:
            if col == user_col:
                continue
            sample  =   ua[col].dropna().astype(str).head(2000)
            tokens  =   [t.strip() for v in sample for t in re.split(r'[;|,\[\]\'" ]+', v) if t.strip()]
            if tokens and sum(t in self.article_index for t in tokens) / len(tokens) >= 0.5:
                article_cols.append(col)
        if not article_cols:
            log_and_print(path_log, f"user_articles.csv: coluna de IDs de artigos não detetada (colunas: {list(ua.columns)}): ficheiro ignorado", "info")
            return

        for uid, *cells in zip(ua[user_col].astype(str).str.strip(), *[ua[c] for c in article_cols]):
            for cell in cells:
                if pd.isna(cell):
                    continue
                for token in re.split(r'[;|,\[\]\'" ]+', str(cell)):
                    idx =   self.article_index.get(token.strip())
                    if idx is not None:
                        self.user_id_to_articles.setdefault(uid, set()).add(idx)

        log_and_print(
            path_log,
            f"user_articles.csv: coluna de utilizador='{user_col}' (cobre {best*100:.0f}% dos utilizadores), "
            f"colunas de artigos={article_cols}, utilizadores com artigos={len(self.user_id_to_articles)}",
            "info"
        )

    def own_articles(self, user_id) -> Set[int]:
        """Índices dos artigos de que o utilizador é autor (união de todas as fontes)."""
        uid     =   str(user_id)
        found   =   set(self.user_id_to_articles.get(uid, set()))

        keys    =   self._user_keys(uid)
        for name in self.user_names.get(uid, ()):
            keys    +=  self._user_keys(name)
        for key in keys:
            found   |=  self.user_to_articles.get(key, set())
        return found

    # ------------------------------------------------------------------ entidades
    def resolve_entity(self, item_id=None, item_name=None) -> Optional[int]:
        """Índice da entidade no CSV, por ID (preferido) ou por nome normalizado."""
        if item_id is not None and not (isinstance(item_id, float) and np.isnan(item_id)):
            idx =   self.entity_by_id.get(normalize_id(item_id))
            if idx is not None:
                return idx
        if item_name is not None and not (isinstance(item_name, float) and np.isnan(item_name)):
            idx =   self.entity_by_name.get(normalize_text(item_name))
            if idx is not None:
                return idx
        return None

    # ------------------------------------------------------------------ recomendação
    """
        Recomenda artigos a partir das entidades recomendadas a um utilizador
        Args:
            user_id: ID do utilizador
            entity_recommendations: lista de dicts com 'item_id', 'item_name', 'score' (já ordenada)
            top_k: número de artigos
    """
    def recommend_articles_for_user(self, user_id: str, entity_recommendations: List[Dict],
                                    top_k: int = 10) -> List[Dict]:
        if self.entities_df is None or self.articles_df is None:
            log_and_print(self.cfg.path_log, "Dados não carregados correctamente", "error")
            return []

        n_articles  =   len(self.article_ids)
        scores      =   np.zeros(n_articles)
        counts      =   np.zeros(n_articles)
        n_recs      =   len(entity_recommendations)

        for rank, rec in enumerate(entity_recommendations):
            self.match_stats['entities_total']  +=  1
            entity_idx  =   self.resolve_entity(rec.get('item_id'), rec.get('item_name'))
            if entity_idx is None:
                continue
            self.match_stats['entities_matched']    +=  1

            articles    =   self.entity_articles[entity_idx]
            if len(articles) == 0:
                continue
            weight  =   (n_recs - rank) / n_recs * self.idf[entity_idx]
            scores[articles]    +=  weight
            counts[articles]    +=  1

        #   Excluir os artigos do próprio utilizador
        own =   self.own_articles(user_id)
        if own:
            own_idx =   np.fromiter(own, dtype=np.int64)
            scores[own_idx] =   0.0
            counts[own_idx] =   0.0

        valid   =   np.where(counts > 0)[0]
        if len(valid) == 0:
            return []

        length_norm =   np.power(np.maximum(self.article_n_entities[valid], 1.0), self.LENGTH_NORM_EXPONENT)
        boost       =   1.0 + self.DIVERSITY_BOOST_MAX * np.minimum(counts[valid] / 5.0, 1.0)
        final       =   scores[valid] / length_norm * boost

        k   =   min(top_k, len(valid))
        top =   np.argpartition(-final, k - 1)[:k]
        top =   top[np.argsort(-final[top], kind='stable')]

        recommendations =   []
        for position in top:
            article_idx =   int(valid[position])
            abstract    =   self.article_abstract[article_idx]
            recommendations.append({
                'article_id':       self.article_ids[article_idx],
                'title':            self.article_title[article_idx] or 'Título não disponível',
                'authors':          self.article_authors[article_idx] or 'Autores não disponíveis',
                'journal':          self.article_journal[article_idx] or 'Jornal não disponível',
                'year':             self.article_date[article_idx] or 'Data não disponível',
                'score':            float(final[position]),
                'entities_count':   int(counts[article_idx]),
                'abstract':         (abstract[:200] + '...') if abstract else ''
            })
        return recommendations

    def _get_article_info(self, article_id: str) -> Dict:
        idx =   self.article_index.get(str(article_id))
        if idx is None:
            return {}
        return self.articles_df.iloc[idx].to_dict()

    """
        Gera recomendações de artigos para todos os utilizadores de cada modelo
    """
    def generate_all_article_recommendations(self, model_types: List[str] = None) -> Dict:
        if model_types is None:
            model_types =   DEFAULT_MODEL_TYPES

        all_article_recommendations =   {}
        path_log    =   self.cfg.path_log

        for model_type in model_types:
            log_and_print(path_log, f"Processando recomendações de artigos para {model_type}...", "normal")

            entity_recs =   self._load_entity_recommendations(model_type)
            if not entity_recs:
                log_and_print(path_log, f"Sem recomendações de entidades para {model_type}: ignorado", "warning")
                continue

            self.match_stats    =   {'entities_matched': 0, 'entities_total': 0}
            users_with_own      =   0
            users_failed        =   0
            model_article_recs  =   {}

            for user_id, entity_recommendations in entity_recs.items():
                try:
                    if self.own_articles(user_id):
                        users_with_own  +=  1
                    model_article_recs[user_id] =   self.recommend_articles_for_user(
                        user_id, entity_recommendations, top_k=self.cfg.recommendation_top_k
                    )
                except Exception as e:
                    users_failed    +=  1
                    log_and_print(path_log, f"Erro ao processar utilizador {user_id}: {str(e)}", "error")

            total   =   max(len(entity_recs), 1)
            matched =   self.match_stats['entities_matched'] / max(self.match_stats['entities_total'], 1) * 100
            empty   =   sum(1 for recs in model_article_recs.values() if not recs)
            log_and_print(
                path_log,
                f"[{model_type}] entidades encontradas no CSV: {matched:.1f}% | "
                f"utilizadores com artigos próprios identificados: {users_with_own}/{len(entity_recs)} "
                f"({users_with_own/total*100:.1f}%) | listas vazias: {empty} | falhas: {users_failed}",
                "info"
            )
            if matched < 80:
                log_and_print(path_log, "Taxa de correspondência de entidades baixa: verifique IDs/nomes no CSV de entidades", "warning")
            if users_with_own / total < 0.5:
                log_and_print(path_log, "Poucos utilizadores ligados aos seus artigos: os artigos próprios NÃO estão a ser excluídos e as métricas de artigos ficam inválidas. "
                                        "Verifique 'user_name' no dataset processado e o user_articles.csv", "error")

            all_article_recommendations[model_type] =   model_article_recs
            self._save_article_recommendations(model_type, model_article_recs)

        return all_article_recommendations

    def _load_entity_recommendations(self, model_type: str) -> Dict:
        recs_path   =   os.path.join(get_model_dir(self.cfg, model_type), 'recommendations.json')
        return load_json(recs_path, default={}) or {}

    def _save_article_recommendations(self, model_type: str, recommendations: Dict):
        output_path =   os.path.join(get_model_dir(self.cfg, model_type), 'article_recommendations.json')
        try:
            save_json(output_path, recommendations, indent=2)
            log_and_print(self.cfg.path_log, f"Recomendações de artigos guardadas: {output_path}", "success")
        except Exception as e:
            log_and_print(self.cfg.path_log, f"Erro ao guardar {output_path}: {str(e)}", "error")

    """
        Relatório detalhado das recomendações de um utilizador
    """
    def generate_recommendations_report(self, user_id: str, model_type: str = 'ensemble'):
        path_log    =   self.cfg.path_log

        entity_recs =   self._load_entity_recommendations(model_type)
        article_recs    =   load_json(os.path.join(get_model_dir(self.cfg, model_type), 'article_recommendations.json'), default={}) or {}

        if user_id in entity_recs and user_id in article_recs:
            log_and_print(path_log, f"\n=== RELATÓRIO DE RECOMENDAÇÕES PARA UTILIZADOR {user_id} ({model_type}) ===", "normal")

            log_and_print(path_log, "\nENTIDADES RECOMENDADAS:", "normal")
            for i, entity in enumerate(entity_recs[user_id][:5], 1):
                log_and_print(path_log, f"  {i}. {entity['item_name']} (Score: {entity['score']:.4f})", "normal")

            log_and_print(path_log, "\nARTIGOS RECOMENDADOS:", "normal")
            for i, article in enumerate(article_recs[user_id][:5], 1):
                log_and_print(path_log, f"  {i}. {str(article['title'])[:80]}...", "normal")
                log_and_print(path_log, f"     Score: {article['score']:.4f} | Entidades: {article['entities_count']}", "normal")
                log_and_print(path_log, f"     Autores: {str(article['authors'])[:100]}...", "normal")


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)

    article_recommender =   ArticleRecommender(cfg)
    all_recommendations =   article_recommender.generate_all_article_recommendations()

    if all_recommendations:
        first_model =   'ensemble' if 'ensemble' in all_recommendations else list(all_recommendations.keys())[0]
        users       =   list(all_recommendations[first_model].keys())
        if users:
            article_recommender.generate_recommendations_report(users[0], first_model)


if __name__ == "__main__":
    main()
