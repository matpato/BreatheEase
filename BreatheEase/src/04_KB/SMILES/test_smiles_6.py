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

import urllib.request
import urllib.error
import json
import sys

def test_pubchem(chebi_id):
    """Tenta obter SMILES via PubChem e mostra resultado."""
    chebi_num = chebi_id.replace('CHEBI:', '')
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/{chebi_num}/property/CanonicalSMILES/JSON"
    print(f"URL: {url}")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            props = data.get('PropertyTable', {}).get('Properties', [])
            if props:
                smiles = props[0].get('CanonicalSMILES')
                print(f"SUCESSO: {chebi_id} -> SMILES: {smiles}")
                return smiles
            else:
                print(f"ERRO: Nenhuma propriedade encontrada para {chebi_id}")
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.reason}")
        # Tenta ler o corpo da resposta se disponível
        try:
            body = e.read().decode()
            print(f"Corpo da resposta: {body[:200]}")
        except:
            pass
    except Exception as e:
        print(f"ERRO: {type(e).__name__}: {e}")
    return None

def test_connectivity():
    """Testa conectividade básica com a internet."""
    import socket
    hosts = ['pubchem.ncbi.nlm.nih.gov', 'www.ebi.ac.uk', '8.8.8.8']
    for host in hosts:
        try:
            ip = socket.gethostbyname(host)
            print(f"DNS OK: {host} -> {ip}")
        except socket.gaierror:
            print(f"DNS FALHOU: {host}")

if __name__ == "__main__":
    print("=== DIAGNÓSTICO DE REDE ===")
    test_connectivity()
    print("\n=== TESTE PARA CHEBI:26833 ===")
    test_pubchem("CHEBI:26833")
    print("\n=== TESTE PARA CHEBI:16643 ===")
    test_pubchem("CHEBI:16643")