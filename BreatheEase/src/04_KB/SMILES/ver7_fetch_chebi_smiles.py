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
#                                                                                       #
#   EXECUTAR NA MÁQUINA HOST (fora do Docker), onde há acesso à internet.               #
#                                                                                       #
#   Este script testa TODAS as estratégias de obtenção de SMILES para ChEBI:            #
#     1. bioservices.ChEBI SOAP  — método usado no projecto original da Matilde Pato    #
#     2. PubChem REST (JSON)     — via xref ChEBI ID                                    #
#     3. ChEBI REST (XML)        — endpoint REST directo do EBI                         #
#     4. urllib (sem requests)   — testar se o problema é da biblioteca requests        #
#                                                                                       #
#   Para cada estratégia mostra:                                                        #
#     - Se está disponível (módulo instalado)                                           #
#     - Se consegue ligar ao servidor                                                   #
#     - Se obtém um SMILES válido                                                       #
#     - O erro exacto se falhar                                                         #
#                                                                                       #
#   Depois usa as estratégias que funcionaram para gerar o CSV completo.                #
#                                                                                       #
#   Pré-requisitos:                                                                     #
#       pip install mysql-connector-python pandas requests bioservices                  #
#                                                                                       #
#   Execução:                                                                           #
#       python fetch_chebi_smiles.py                                                    #
#                                                                                       #
#########################################################################################

import os
import sys
import time
import pandas as pd
import xml.etree.ElementTree as ET
from datetime import datetime


# ------------------------------------------------------------------------------- #
#   CONFIGURAÇÃO
# ------------------------------------------------------------------------------- #
MYSQL_HOST      = "127.0.0.1"
MYSQL_PORT      = 3306
MYSQL_USER      = "root"
MYSQL_PASSWORD  = "1234"
MYSQL_DATABASE  = "entities_similarities"
SMILES_TABLE    = "similarity_chebi"
OUTPUT_CSV      = os.path.join("data", "chebi_smiles_cache.csv")

USER_AGENT = "BreatheEaseScholar/1.0 (a45330@alunos.isel.pt; academic research)"

# IDs de teste — usados para diagnosticar cada estratégia
TEST_IDS = ["CHEBI:26833", "CHEBI:15361", "CHEBI:16643"]


# ------------------------------------------------------------------------------- #
#   
# ------------------------------------------------------------------------------- #
def _ts():
    return datetime.now().strftime('%H:%M:%S')

def _sep(char="─", n=65):
    print(char * n)

def _ok(msg):
    print(f"  ✓  {msg}")

def _fail(msg):
    print(f"  ✗  {msg}")

def _info(msg):
    print(f"  ℹ  {msg}")

def _warn(msg):
    print(f"  ⚠  {msg}")


# ------------------------------------------------------------------------------- #
#   ESTRATÉGIA 1: bioservices SOAP (projecto original)
# ------------------------------------------------------------------------------- #
def diagnose_bioservices(test_id: str) -> tuple:
    """
    Testa a obtenção de SMILES via bioservices.ChEBI (SOAP).
    Método usado no projecto original da Matilde Pato.
    Retorna (disponivel, funciona, smiles, erro).
    """
    _sep()
    print(f"ESTRATÉGIA 1 — bioservices.ChEBI (SOAP) — método original Matilde Pato")
    _sep()

    # Verificar se o módulo está instalado
    try:
        from bioservices import ChEBI
        _ok("Módulo bioservices importado com sucesso")
    except ImportError as e:
        _fail(f"bioservices não está instalado: {e}")
        _info("Instala com: pip install bioservices")
        return False, False, None, str(e)

    # Tentar criar o cliente (acede ao WSDL no construtor)
    print(f"\n  A criar ChEBI() — acede ao WSDL: http://www.ebi.ac.uk/webservices/chebi/2.0/webservice?wsdl")
    client = None
    try:
        client = ChEBI()
        _ok("ChEBI() criado com sucesso — servidor WSDL disponível")
    except Exception as e:
        _fail(f"ChEBI() falhou no construtor: {e}")
        _info("Causa provável: servidor WSDL do EBI indisponível ou a devolver HTTP 500")
        _info("Este é o problema que ocorria dentro do Docker")
        return True, False, None, str(e)

    # Tentar obter o SMILES
    print(f"\n  A obter SMILES para {test_id}...")
    try:
        entity = client.getCompleteEntity(test_id)
        smiles = getattr(entity, 'smiles', None)
        if smiles:
            _ok(f"SMILES obtido: {smiles[:60]}{'...' if len(smiles) > 60 else ''}")
            return True, True, smiles, None
        else:
            _warn(f"Entidade obtida mas sem SMILES (entidade genérica/sem estrutura)")
            return True, True, None, "sem smiles na entidade"
    except Exception as e:
        _fail(f"getCompleteEntity falhou: {e}")
        return True, False, None, str(e)


# ------------------------------------------------------------------------------- #
#   ESTRATÉGIA 2: PubChem REST via requests
# ------------------------------------------------------------------------------- #
def diagnose_pubchem_requests(test_id: str) -> tuple:
    """
    Testa a obtenção de SMILES via PubChem PUG-REST usando a biblioteca requests.
    Retorna (disponivel, funciona, smiles, erro).
    """
    _sep()
    print(f"ESTRATÉGIA 2 — PubChem REST (biblioteca requests)")
    _sep()

    # Verificar módulo requests
    try:
        import requests
        _ok(f"Módulo requests importado (versão: {requests.__version__})")
    except ImportError as e:
        _fail(f"requests não está instalado: {e}")
        _info("Instala com: pip install requests")
        return False, False, None, str(e)

    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
        f"{test_id}/property/CanonicalSMILES,IsomericSMILES/JSON"
    )
    print(f"\n  URL: {url}")

    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        _ok(f"HTTP {r.status_code}")
        if r.status_code == 404:
            _warn(f"ID {test_id} não encontrado no PubChem (HTTP 404)")
            return True, True, None, "404 not found"
        r.raise_for_status()
        data  = r.json()
        props = data.get('PropertyTable', {}).get('Properties', [])
        for prop in props:
            smiles = prop.get('CanonicalSMILES') or prop.get('IsomericSMILES')
            if smiles:
                _ok(f"SMILES obtido: {smiles[:60]}{'...' if len(smiles) > 60 else ''}")
                return True, True, smiles, None
        _warn("Resposta recebida mas sem propriedade SMILES")
        return True, True, None, "sem smiles na resposta"
    except requests.exceptions.SSLError as e:
        _fail(f"Erro SSL: {e}")
        _info("Este foi o erro que ocorria dentro do Docker (SSLZeroReturnError)")
        return True, False, None, str(e)
    except requests.exceptions.ConnectionError as e:
        _fail(f"Erro de ligação: {e}")
        _info("Sem acesso à internet ou DNS falhou")
        return True, False, None, str(e)
    except requests.exceptions.Timeout:
        _fail("Timeout (30s)")
        return True, False, None, "timeout"
    except Exception as e:
        _fail(f"Erro inesperado: {e}")
        return True, False, None, str(e)


# ------------------------------------------------------------------------------- #
#   ESTRATÉGIA 3: ChEBI REST via requests
# ------------------------------------------------------------------------------- #
def diagnose_chebi_rest_requests(test_id: str) -> tuple:
    """
    Testa a obtenção de SMILES via API REST do EBI usando requests.
    Retorna (disponivel, funciona, smiles, erro).
    """
    _sep()
    print(f"ESTRATÉGIA 3 — ChEBI REST XML (biblioteca requests)")
    _sep()

    try:
        import requests
    except ImportError as e:
        _fail(f"requests não está instalado: {e}")
        return False, False, None, str(e)

    url = f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={test_id}"
    print(f"\n  URL: {url}")

    try:
        r = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/xml"},
            timeout=30
        )
        _ok(f"HTTP {r.status_code}")
        if r.status_code == 404:
            _warn(f"ID {test_id} não encontrado (HTTP 404)")
            return True, True, None, "404 not found"
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag.lower() == 'smiles' and elem.text and elem.text.strip():
                smiles = elem.text.strip()
                _ok(f"SMILES obtido: {smiles[:60]}{'...' if len(smiles) > 60 else ''}")
                return True, True, smiles, None
        _warn("Resposta XML recebida mas sem tag <smiles>")
        _info("Esta entidade pode não ter estrutura molecular definida")
        return True, True, None, "sem tag smiles no XML"
    except requests.exceptions.SSLError as e:
        _fail(f"Erro SSL: {e}")
        return True, False, None, str(e)
    except requests.exceptions.ConnectionError as e:
        _fail(f"Erro de ligação: {e}")
        return True, False, None, str(e)
    except requests.exceptions.Timeout:
        _fail("Timeout (30s)")
        return True, False, None, "timeout"
    except Exception as e:
        _fail(f"Erro inesperado: {e}")
        return True, False, None, str(e)


# ------------------------------------------------------------------------------- #
#   ESTRATÉGIA 4: PubChem via urllib (sem requests)
# ------------------------------------------------------------------------------- #
def diagnose_pubchem_urllib(test_id: str) -> tuple:
    """
    Testa a obtenção de SMILES via PubChem usando urllib (biblioteca padrão do Python).
    Útil para isolar se o problema é específico da biblioteca requests.
    Retorna (disponivel, funciona, smiles, erro).
    """
    _sep()
    print(f"ESTRATÉGIA 4 — PubChem REST (urllib — biblioteca padrão Python)")
    _sep()

    import urllib.request
    import json as _json

    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
        f"{test_id}/property/CanonicalSMILES,IsomericSMILES/JSON"
    )
    print(f"\n  URL: {url}")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            _ok(f"HTTP {status}")
            data  = _json.loads(resp.read())
            props = data.get('PropertyTable', {}).get('Properties', [])
            for prop in props:
                smiles = prop.get('CanonicalSMILES') or prop.get('IsomericSMILES')
                if smiles:
                    _ok(f"SMILES obtido: {smiles[:60]}{'...' if len(smiles) > 60 else ''}")
                    return True, True, smiles, None
            _warn("Resposta recebida mas sem SMILES")
            return True, True, None, "sem smiles na resposta"
    except urllib.error.HTTPError as e:
        if e.code == 404:
            _warn(f"HTTP 404 — ID não encontrado no PubChem")
            return True, True, None, "404"
        _fail(f"HTTP {e.code}: {e.reason}")
        return True, False, None, str(e)
    except urllib.error.URLError as e:
        _fail(f"Erro de URL/rede: {e.reason}")
        _info("Pode ser DNS, SSL ou sem acesso à internet")
        return True, False, None, str(e)
    except Exception as e:
        _fail(f"Erro inesperado: {e}")
        return True, False, None, str(e)


# ------------------------------------------------------------------------------- #
#   ESTRATÉGIA 5: ChEBI REST via urllib (sem requests)
# ------------------------------------------------------------------------------- #
def diagnose_chebi_rest_urllib(test_id: str) -> tuple:
    """
    Testa a obtenção de SMILES via ChEBI REST usando urllib.
    Retorna (disponivel, funciona, smiles, erro).
    """
    _sep()
    print(f"ESTRATÉGIA 5 — ChEBI REST XML (urllib — biblioteca padrão Python)")
    _sep()

    import urllib.request

    url = f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={test_id}"
    print(f"\n  URL: {url}")

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/xml"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            _ok(f"HTTP {resp.status}")
            root = ET.fromstring(resp.read())
            for elem in root.iter():
                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                if tag.lower() == 'smiles' and elem.text and elem.text.strip():
                    smiles = elem.text.strip()
                    _ok(f"SMILES obtido: {smiles[:60]}{'...' if len(smiles) > 60 else ''}")
                    return True, True, smiles, None
            _warn("XML recebido mas sem tag <smiles>")
            return True, True, None, "sem tag smiles"
    except Exception as e:
        _fail(f"Erro: {e}")
        return True, False, None, str(e)


# ------------------------------------------------------------------------------- #
#   OBTER IDs DA BD
# ------------------------------------------------------------------------------- #
def get_unique_chebi_ids() -> list:
    try:
        import mysql.connector as connector
    except ImportError:
        print("ERRO: mysql-connector-python não instalado.")
        print("Instala com: pip install mysql-connector-python")
        sys.exit(1)

    print(f"[{_ts()}] A ligar ao MySQL em {MYSQL_HOST}:{MYSQL_PORT}...")
    try:
        conn = connector.connect(
            host=MYSQL_HOST, port=MYSQL_PORT,
            user=MYSQL_USER, password=MYSQL_PASSWORD,
            database=MYSQL_DATABASE,
            auth_plugin='mysql_native_password'
        )
    except Exception as e:
        print(f"ERRO ao ligar ao MySQL: {e}")
        sys.exit(1)

    cursor = conn.cursor()
    cursor.execute(
        f"SELECT DISTINCT comp_1 FROM {SMILES_TABLE} "
        f"UNION SELECT DISTINCT comp_2 FROM {SMILES_TABLE}"
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    ids = []
    for (raw,) in rows:
        if raw is not None:
            try:
                ids.append(f"CHEBI:{int(float(str(raw)))}")
            except (ValueError, TypeError):
                pass

    print(f"[{_ts()}] {len(ids)} IDs ChEBI únicos encontrados na BD.")
    return ids


# ------------------------------------------------------------------------------- #
#   GERAÇÃO DO CSV COMPLETO
# ------------------------------------------------------------------------------- #
def fetch_all_smiles(chebi_ids: list, strategies: list) -> dict:
    """
    Obtém SMILES para todos os IDs usando as estratégias que funcionaram.
    strategies: lista de funções (estratégia, nome) ordenadas por preferência.
    """
    records    = {}
    total      = len(chebi_ids)
    start      = datetime.now()

    print(f"\n[{_ts()}] A obter SMILES para {total} entidades...\n")

    for i, chebi_id in enumerate(chebi_ids):
        smiles = None
        source = None

        for fn, name in strategies:
            try:
                smiles = fn(chebi_id)
                if smiles:
                    source = name
                    break
            except Exception:
                continue

        if smiles:
            records[chebi_id] = smiles

        if (i + 1) % 25 == 0 or (i + 1) == total:
            elapsed   = (datetime.now() - start).total_seconds()
            remaining = (elapsed / (i + 1)) * (total - i - 1)
            print(
                f"  [{i+1:4d}/{total}] {int((i+1)/total*100):3d}% | "
                f"obtidos={len(records)} | "
                f"sem SMILES={i+1-len(records)} | "
                f"restante ≈ {remaining/60:.1f} min"
            )

        time.sleep(0.25)  # respeitar rate limit PubChem

    return records


# ------------------------------------------------------------------------------- #
#   MAIN
# ------------------------------------------------------------------------------- #
def main():
    print("\n" + "=" * 65)
    print("  fetch_chebi_smiles.py v3.0 — diagnóstico e geração de CSV")
    print("=" * 65)
    print(f"\nMáquina host — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    test_id = TEST_IDS[0]
    print(f"ID de teste: {test_id}\n")

    # ------------------------------------------------------------------ #
    #   FASE 1 — DIAGNÓSTICO DE TODAS AS ESTRATÉGIAS
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("  FASE 1 — DIAGNÓSTICO DE ESTRATÉGIAS")
    print("=" * 65)

    results = {}

    results['bioservices'] = diagnose_bioservices(test_id)
    print()
    results['pubchem_requests'] = diagnose_pubchem_requests(test_id)
    print()
    results['chebi_rest_requests'] = diagnose_chebi_rest_requests(test_id)
    print()
    results['pubchem_urllib'] = diagnose_pubchem_urllib(test_id)
    print()
    results['chebi_rest_urllib'] = diagnose_chebi_rest_urllib(test_id)

    # ------------------------------------------------------------------ #
    #   RESUMO DO DIAGNÓSTICO
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("  RESUMO DO DIAGNÓSTICO")
    print("=" * 65)

    nomes = {
        'bioservices':          'bioservices SOAP (original Matilde Pato)',
        'pubchem_requests':     'PubChem REST via requests',
        'chebi_rest_requests':  'ChEBI REST XML via requests',
        'pubchem_urllib':       'PubChem REST via urllib',
        'chebi_rest_urllib':    'ChEBI REST XML via urllib',
    }

    funcionam = []
    for key, (disponivel, funciona, smiles, erro) in results.items():
        nome = nomes[key]
        print(f"  [{key}] {nome}")
        if not disponivel:
            print(f"       → módulo não instalado")
        elif not funciona:
            print(f"       → falhou: {erro[:80] if erro else 'desconhecido'}")
        elif smiles is None:
            print(f"       → conecta mas sem SMILES para o ID de teste")
            funcionam.append(key)
        else:
            print(f"       → SMILES obtido com sucesso")
            funcionam.append(key)

    print()
    if not funcionam:
        print("NENHUMA estratégia funcionou.")
        print("Verifica a tua ligação à internet e tenta novamente.")
        sys.exit(1)

    print(f"Estratégias funcionais: {', '.join(funcionam)}")

    # ------------------------------------------------------------------ #
    #   TESTE COM MÚLTIPLOS IDs para confirmar consistência
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("  TESTE COM 3 IDs ADICIONAIS (confirmar consistência)")
    print("=" * 65)

    for tid in TEST_IDS:
        print(f"\n  ID: {tid}")
        for key in funcionam:
            try:
                if key == 'bioservices':
                    from bioservices import ChEBI
                    c     = ChEBI()
                    ent   = c.getCompleteEntity(tid)
                    smi   = getattr(ent, 'smiles', None)
                elif key == 'pubchem_requests':
                    import requests
                    r     = requests.get(
                        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
                        f"{tid}/property/CanonicalSMILES/JSON",
                        headers={"User-Agent": USER_AGENT}, timeout=20
                    )
                    props = r.json().get('PropertyTable', {}).get('Properties', [{}])
                    smi   = props[0].get('CanonicalSMILES') if props else None
                elif key == 'chebi_rest_requests':
                    import requests
                    r     = requests.get(
                        f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={tid}",
                        headers={"User-Agent": USER_AGENT}, timeout=20
                    )
                    root  = ET.fromstring(r.content)
                    smi   = next(
                        (e.text.strip() for e in root.iter()
                         if (e.tag.split('}')[-1] if '}' in e.tag else e.tag).lower() == 'smiles'
                         and e.text),
                        None
                    )
                elif key == 'pubchem_urllib':
                    import urllib.request, json as _j
                    req   = urllib.request.Request(
                        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
                        f"{tid}/property/CanonicalSMILES/JSON",
                        headers={"User-Agent": USER_AGENT}
                    )
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        props = _j.loads(resp.read()).get('PropertyTable', {}).get('Properties', [{}])
                        smi   = props[0].get('CanonicalSMILES') if props else None
                elif key == 'chebi_rest_urllib':
                    import urllib.request
                    req   = urllib.request.Request(
                        f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={tid}",
                        headers={"User-Agent": USER_AGENT}
                    )
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        root  = ET.fromstring(resp.read())
                        smi   = next(
                            (e.text.strip() for e in root.iter()
                             if (e.tag.split('}')[-1] if '}' in e.tag else e.tag).lower() == 'smiles'
                             and e.text),
                            None
                        )
                else:
                    smi = None

                if smi:
                    print(f"    [{key}] {smi[:50]}{'...' if len(smi) > 50 else ''}")
                else:
                    print(f"    [{key}] sem SMILES (entidade sem estrutura)")
            except Exception as e:
                print(f"    [{key}] erro: {str(e)[:60]}")
        time.sleep(0.3)

    # ------------------------------------------------------------------ #
    #   FASE 2 — GERAR CSV COMPLETO
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("  FASE 2 — GERAÇÃO DO CSV COMPLETO")
    print("=" * 65)

    resp = input("\nGerar o CSV completo agora? (S/n): ").strip().lower()
    if resp == 'n':
        print("CSV não gerado. Corre o script novamente quando quiseres gerar.")
        return

    # Carregar cache existente
    existing = {}
    if os.path.exists(OUTPUT_CSV):
        try:
            df_ex    = pd.read_csv(OUTPUT_CSV).dropna(subset=['chebi', 'smile'])
            existing = dict(zip(df_ex['chebi'], df_ex['smile']))
            print(f"\nCache existente: {len(existing)} entradas")
        except Exception:
            pass

    # Ler IDs da BD
    chebi_ids     = get_unique_chebi_ids()
    ids_to_fetch  = [cid for cid in chebi_ids if cid not in existing]
    print(f"IDs a obter: {len(ids_to_fetch)} (já em cache: {len(existing)})")

    if not ids_to_fetch:
        print("Todos os IDs já estão em cache.")
        print(f"\nPróximo passo: corre o run_2.py normalmente.")
        return

    # Construir lista de estratégias na ordem de preferência
    # (as que funcionaram primeiro)
    strategy_fns = []
    strategy_map = {
        'pubchem_requests': lambda cid: _smiles_pubchem_req(cid),
        'chebi_rest_requests': lambda cid: _smiles_chebi_req(cid),
        'pubchem_urllib': lambda cid: _smiles_pubchem_url(cid),
        'chebi_rest_urllib': lambda cid: _smiles_chebi_url(cid),
        'bioservices': lambda cid: _smiles_bioservices(cid),
    }
    # PubChem via requests primeiro, depois fallbacks
    preferred_order = [
        'pubchem_requests', 'chebi_rest_requests',
        'pubchem_urllib', 'chebi_rest_urllib', 'bioservices'
    ]
    for k in preferred_order:
        if k in funcionam:
            strategy_fns.append((strategy_map[k], k))

    if not strategy_fns:
        print("Nenhuma estratégia disponível para gerar o CSV.")
        return

    print(f"Estratégias a usar (por ordem): {', '.join(n for _, n in strategy_fns)}")

    new_records = fetch_all_smiles(ids_to_fetch, strategy_fns)

    # Juntar com cache existente e guardar
    all_records = {**existing, **new_records}
    os.makedirs(os.path.dirname(OUTPUT_CSV) if os.path.dirname(OUTPUT_CSV) else ".", exist_ok=True)
    pd.DataFrame(
        [{'chebi': k, 'smile': v} for k, v in all_records.items()],
        columns=['chebi', 'smile']
    ).to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*65}")
    print(f"CSV GERADO: {OUTPUT_CSV}")
    print(f"  Total entradas: {len(all_records)}")
    print(f"  Novas:          {len(new_records)}")
    print(f"  Sem SMILES:     {len(ids_to_fetch) - len(new_records)}")
    print(f"{'='*65}")
    print(f"\nPróximo passo: corre o run_2.py normalmente.")
    print(f"O action_4 vai ler {OUTPUT_CSV} automaticamente.\n")


# ------------------------------------------------------------------------------- #
#   FUNÇÕES DE OBTENÇÃO PARA O CSV
# ------------------------------------------------------------------------------- #
def _smiles_pubchem_req(chebi_id: str):
    import requests
    r = requests.get(
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
        f"{chebi_id}/property/CanonicalSMILES,IsomericSMILES/JSON",
        headers={"User-Agent": USER_AGENT}, timeout=30
    )
    if r.status_code == 404: return None
    r.raise_for_status()
    for p in r.json().get('PropertyTable', {}).get('Properties', []):
        s = p.get('CanonicalSMILES') or p.get('IsomericSMILES')
        if s: return s.strip()
    return None

def _smiles_chebi_req(chebi_id: str):
    import requests
    r = requests.get(
        f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={chebi_id}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/xml"}, timeout=30
    )
    if r.status_code == 404: return None
    r.raise_for_status()
    root = ET.fromstring(r.content)
    for e in root.iter():
        t = e.tag.split('}')[-1] if '}' in e.tag else e.tag
        if t.lower() == 'smiles' and e.text: return e.text.strip()
    return None

def _smiles_pubchem_url(chebi_id: str):
    import urllib.request, json as _j
    req = urllib.request.Request(
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
        f"{chebi_id}/property/CanonicalSMILES,IsomericSMILES/JSON",
        headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        for p in _j.loads(resp.read()).get('PropertyTable', {}).get('Properties', []):
            s = p.get('CanonicalSMILES') or p.get('IsomericSMILES')
            if s: return s.strip()
    return None

def _smiles_chebi_url(chebi_id: str):
    import urllib.request
    req = urllib.request.Request(
        f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={chebi_id}",
        headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())
        for e in root.iter():
            t = e.tag.split('}')[-1] if '}' in e.tag else e.tag
            if t.lower() == 'smiles' and e.text: return e.text.strip()
    return None

def _smiles_bioservices(chebi_id: str):
    from bioservices import ChEBI
    c   = ChEBI()
    ent = c.getCompleteEntity(chebi_id)
    smi = getattr(ent, 'smiles', None)
    return smi if smi else None


if __name__ == "__main__":
    main()
