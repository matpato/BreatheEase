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

# from rdflib import Graph, Literal, Namespace, URIRef
# from bioservices import ChEBI
# import sys 
# import pkg_resources
# pkg_resources.require("pyparsing==2.4.7")
# import pyparsing
# from rdflib.namespace import RDF, RDFS

import os
import ssmpy

import urllib.request
import requests
import shutil
import rdflib
from rdflib import Graph, URIRef

from bioservices import ChEBI

from rdflib.namespace import RDFS, SKOS

from utils.u0_system.utils_0_1_prints import log_and_print
# from utils.utils_4_0_ontologies import MyConfiguration, ProjectPhase


def load_ontology(path_log, path):
    try:
        # g = rdflib.Graph()
        g = Graph()
        g.parse(path)  # em vez de load(path) para melhor tratamento de erros
        # g.parse(path, format="xml")  # Forçar parser XML
        log_and_print(path_log, f"Ontologia carregada: {path}","normal")
        return g
    except Exception as e:
        # print(f"Erro ao analisar ontologia {path}: {str(e)}")
        log_and_print(path_log, f"Erro ao analisar ontologia {path}: {str(e)}","error")
        #   em vez de None retorna grafo vazio
        return Graph()
    
# Verifica se uma ontologia foi carregada corretamente
def verify_ontology_load(graph, ontology_name):
    
    if graph is None:
        return False, "Grafo não foi criado"
    
    if len(graph) == 0:
        return False, "Grafo está vazio (sem triplos)"
    
    #   Verifica se há classes na ontologia
    class_count =   0
    for s, p, o in graph:
        if p == rdflib.RDF.type and o == rdflib.OWL.Class:
            class_count += 1
    
    if class_count == 0:
        return False, "Nenhuma classe OWL encontrada na ontologia"
    
    message =   f"Ontologia válida com {len(graph)} triplos e {class_count} classes"
    return True, message

#   Obter caminhos das ontologias
def get_owl_path(cfg, entity):
    if entity == 'doid':
        return cfg.path_owl_doid
    elif entity == 'hp':
        return cfg.path_owl_hp
    elif entity == 'go':
        return cfg.path_owl_go
    elif entity == 'chebi':
        return cfg.path_owl_chebi
    return ''

#   obter caminhos das bases de dados
def get_db_path(cfg, entity):
    if entity == 'doid':
        return cfg.path_db_doid
    elif entity == 'hp':
        return cfg.path_db_hp
    elif entity == 'go':
        return cfg.path_db_go
    elif entity == 'chebi':
        return cfg.path_db_chebi
    return ''

#   Update ontologies
def update_onto(cfg, lexicons):
    path_log    =   cfg.path_log

    # print("Download latest obo files and process lexicons")
    log_and_print(path_log, "Descarregar os últimos ficheiros obo e processar os léxicos", "normal")

    #   Verificar Léxicos
    if len(lexicons) == 0:
        lexicons = ["doid", "hp", "go", "chebi"] 

    for l in lexicons:
        # print(f"\n--- Ontologia: {l} ---")
        log_and_print(path_log, f"--- Ontologia: {l} ---", "normal")

        #   Obter Owl e DB
        path_owl    =   get_owl_path(cfg, l)
        path_db     =   get_db_path(cfg, l)

        # print(f"Verificando: {path_owl}")
        log_and_print(path_log, f"Verificando: {path_owl}", "normal")

        if not os.path.exists(path_owl):
            # print(f"Arquivo OWL não encontrado: {path_owl}")
            log_and_print(path_log, f"Arquivo OWL não encontrado: {path_owl}", "error")
            continue

        # print(f"Processando para: {path_db}")
        log_and_print(path_log, f"Processando para: {path_db}", "normal")
        if os.path.isfile(path_db):
            # print(f"Database ontology ``{l}.db'' já existe.")
            log_and_print(path_log, f"Database ontology ``{l}.db'' já existe.", "success")
        else:
            # print("Criando semantic base...")
            log_and_print(path_log, f"Criando semantic base...", "normal")
            ssmpy.create_semantic_base(
                path_owl, path_db,
                "http://purl.obolibrary.org/obo/",
                "http://www.w3.org/2000/01/rdf-schema#subClassOf",
                ""
            )
            print(f"Ontologia ``{l}'' processada com sucesso!")
            log_and_print(path_log, f"Ontologia ``{l}'' processada com sucesso!", "success")

'''
Download owl file and save it in a pre-defined folder. If <path>
    does not exist script will create it in current working directory and save 
    file in it
This is written specially to large file. The chunk size that we want to 
    download at a time is specified
:param 
    url: url of the ontology
    path: folder where owl will be save 
'''
def get_owl(path_log, url, path):
    #   Criar pasta caso não exista
    if not os.path.exists(path):
        os.makedirs(path)

    #   Nomes de ficheiros
    filename    =   url.split('/')[-1].replace(" ", "_")
    file_path   =   os.path.join(path, filename)

    # print(f'Downloading ... {filename}')
    log_and_print(path_log, f"Downloading ... {filename}", "normal")

    if url.startswith('ftp'):
        with urllib.request.urlopen(url) as r:
            with open(file_path, 'wb') as f:
                shutil.copyfileobj(r, f)
    else:
        r = requests.get(url, stream = True)
        if r.ok:
            with open(file_path, "wb") as owl:
                for chunk in r.iter_content(chunk_size = 1024 * 8):
                    if chunk:
                        owl.write(chunk)
                        owl.flush()
                        os.fsync(owl.fileno())
        else:
            #    HTTP status code 4XX/5XX
            # print("Download failed: status code {}\n{}".format(r.status_code, r.text))
            message =   f"Download failed: status code {r.status_code}\n{r.text}"
            log_and_print(path_log, message, "error")

""" 
Carrega ontologias para obter entidades
:param 
    onto: string
:return 
    onto: owl graph
"""
def load_items(cfg, onto):
    try:
        if not os.path.exists(get_owl_path(cfg, onto)):
            url =   "http://purl.obolibrary.org/obo/"
            if onto.startswith('chebi'):
                url =   "https://ftp.ebi.ac.uk/pub/databases/chebi/ontology/"

            url =   f"{url}{onto}.owl" # "http://purl.obolibrary.org/obo/chebi/chebi_lite.owl" 
            get_owl(url, path=os.path.dirname(get_owl_path(cfg, onto)))

        #   Criar Graph
        _graph  =   rdflib.Graph()
        # print(f'Loading ... {onto}')
        log_and_print(cfg.path_log, f'Loading ... {onto}', "normal")
        _graph  =   load_ontology(cfg.path_log, path=get_owl_path(cfg, onto))
        # return _graph

        #   Verificar se o grafo contém dados
        if len(_graph) == 0:
            message =   f"O grafo da ontologia {onto} está vazio"
            log_and_print(cfg.path_log, message, "error")
            raise ValueError(message)

        #   Retorna o grafo e status de sucesso
        return _graph, True
     
    except Exception as e:
        message =  f"Erro ao carregar a ontologia {onto}: {str(e)}" 
        # print(message)
        log_and_print(cfg.path_log, message, "error")
        #   Retorna status de falha
        return None, False

'''
    Get entities lables from http://purl.obolibrary.org/obo/ based on items prefix
    :param  lst: list of entities
            graph: items prefix of entities
    :return label: entities label
'''
def get_entities_labels(path_log, graph,lst):
    label = []

    #   Fallback if graph is empty or invalid
    if graph is None or len(graph) == 0:
        return [f"LABEL_{id}" for id in lst]  # Simple fallback
    
    for id in lst:
        uri = URIRef('http://purl.obolibrary.org/obo/' + id)

        lab = None

        # if id.startswith('CHEBI'):
        #     lab = graph.label(uri)
        #     if not lab:
        #         ch = ChEBI()
        #         try:
        #             res = ch.getCompleteEntity(id.replace('_',':'))
        #             if res:
        #                 lab = res.chebiAsciiName
        #         except:
        #             print( " Error ")
        #         finally:
        #             print(f'Invalid, obsolete or deleted entity') 
        # else:
        #     lab = graph.label(uri)

        # Tentar RDFS.label
        for l in graph.objects(uri, RDFS.label):
            lab =   str(l)
            break
        
        #   Se não encontrado, tentar SKOS.prefLabel
        if lab is None:
            for l in graph.objects(uri, SKOS.prefLabel):
                lab =   str(l)
                break
        
        if lab is None and id.startswith('CHEBI'):
            try:
                ch  =   ChEBI()
                res =   ch.getCompleteEntity(id.replace('_',':'))
                if res:
                    lab =   res.chebiAsciiName
            except Exception as e:
                message =   f"Erro ao buscar ChEBI {id}: {str(e)}"
                # print(message)
                log_and_print(path_log, message, "error")

        #   Fallback: usar ID se nenhum rótulo for encontrado
        if lab is None:
            lab =   id.replace('_', ':')
        
        label.append(lab)
    return label