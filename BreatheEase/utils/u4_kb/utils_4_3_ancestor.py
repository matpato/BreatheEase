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

# import pkg_resources
# pkg_resources.require("pyparsing==2.4.7")
# import pyparsing

# from rdflib import Graph, Literal, Namespace, URIRef
# from rdflib.namespace import RDF, RDFS

from rdflib import Graph, Namespace
from rdflib.namespace import RDFS
import logging

# Configure logging
# logging.basicConfig(level=logging.INFO)
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class GetAncestors:
    """
        Initialize ontology query helper
        :param ns_uri: Base namespace URI (e.g., "http://purl.obolibrary.org/obo/")
    """
    def __init__(self,ns_uri):
        #   Define ONTO namespace
        self.onto_ns    =   Namespace(ns_uri)
        self.OBOL       =   Namespace("http://purl.obolibrary.org/obo/")
    
    """
        Get all ancestors of an entity in the ontology
        :param g: RDFLib Graph object containing the ontology
        :param id: Entity ID without namespace prefix (e.g., "41879")
        :return: List of ancestor URIs
    """
    def get_ancestors(self, g, id):
        entity_uri  =   self.onto_ns[f'{id}']
        
        #   Lista para armazenar os antepassados da entidade
        ancestors   =   []

        #   Função recursiva para encontrar os antepassados da entidade
        def find_ancestors(entity_uri):
            query   =   f"""
                PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                SELECT DISTINCT ?parent
                WHERE {{
                    <{entity_uri}> rdfs:subClassOf ?parent .
                }}
            """
            results =   g.query(query)
            direct_ancestors    =   [
                str(parent) for (parent,) in results 
                # if parent.startswith(self.onto_ns)
                if parent and str(parent).startswith(str(self.onto_ns))
            ]
            
            for ancestor_uri in direct_ancestors:
                if ancestor_uri not in ancestors:
                    ancestors.append(ancestor_uri)
                    find_ancestors(ancestor_uri)

        #   Iniciar a pesquisa recursiva por antepassados
        find_ancestors(entity_uri)
                
        return ancestors
    
    def get_primary_id(self, g, id): 
        entity_uri  =   self.onto_ns[f'{id}']

        #   Consultar o ID primário utilizando o URI da entidade ChEBI
        query   =   f"""
            PREFIX obo: <http://purl.obolibrary.org/obo/>
            SELECT ?primary_id
            WHERE {{
                <{entity_uri}> obo:IAO_0100001 ?primary_id .
            }}
        """

        results =   g.query(query)
        
        for (primary_id,) in results:
            # return primary_id
            if primary_id:
                return str(primary_id)

        #   Retorna None se não encontrar ID primário
        return None
    
#   Examplo de uso:
if __name__ == "__main__":
    #   Carregue a ontologia ChEBI

    #   Substitua pelo caminho para o seu ficheiro OWL de ontologia ChEBI
    owl_file    =   "teste.owl"
    
    g   =   Graph()
    # g.load(owl_file)
    g.parse(owl_file)
        
    #   Substitua '41879' pelo ID ChEBI real que pretende consultar
    # chebi_id = 41879
    chebi_id    =   "41879"
    
    ancestors   =   GetAncestors("http://purl.obolibrary.org/obo/")
    # ancestors = ancestors.get_ancestors(g,chebi_id,'chebi')
    ancestors   =   ancestors.get_ancestors(g, chebi_id)
    for a in ancestors:
        print(f'{chebi_id} - {a}')