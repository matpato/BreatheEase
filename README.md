<div id="top"></div>

<p align="center">
  <a href="https://www.isel.pt" target="_blank">
    <img src="https://www.isel.pt/sites/default/files/001_imagens_isel/Logotipos/ISEL%202025/01_ISEL-Logotipo-RGB_Horizontal-Principal-900_0.png" alt="Logótipo do ISEL / ISEL logo" width="460">
  </a>
</p>

<h1 align="center">BreatheEase Scholar</h1>
<h3 align="center">Sistema de Recomendação Baseado na Aprendizagem Automática para Investigação em Doenças Respiratórias</h3>

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Available-blue.svg)](https://www.docker.com/)
[![MySql](https://img.shields.io/badge/MySQL-8.0-4479A1?logo=mysql&logoColor=white)](https://img.shields.io/badge/MySQL-8.0-4479A1?logo=mysql&logoColor=white)
[![Licença](https://img.shields.io/badge/Licen%C3%A7a%20%2F%20License-MIT-green.svg)](https://img.shields.io/badge/Licen%C3%A7a%20%2F%20License-MIT-green.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25065065.svg)](https://doi.org/10.5281/zenodo.25065065)


---

### Sobre o projeto

Este repositório contém o código desenvolvido na dissertação de mestrado **Sistema de Recomendação Baseado na Aprendizagem Automática para Investigação em Doenças Respiratórias (BreatheEase Scholar)**, realizada no âmbito do Mestrado em Engenharia Informática e de Computadores (MEIC)** do Instituto Superior de Engenharia de Lisboa (ISEL).

| | |
|---|---|
| **Autor** | Fábio Craveiro Rainho |
| **Orientadores** | Doutora Matilde Pós-de-Mina Pato, Doutor Nuno Miguel Soares Datia |
| **Instituição** | Instituto Superior de Engenharia de Lisboa, Departamento de Engenharia Informática e de Computadores |
| **Data** | Dezembro de 2026 |

### Visão geral do sistema

O sistema está organizado num *pipeline* de fases independentes. Cada fase corre num contentor Docker próprio e lê e escreve na pasta `data/`.

| Fase | Pasta | O que faz |
|:---:|---|---|
| 0 | `src/00_TEST` | Verificação do ambiente |
| 1 | `src/01_ELT` | Recolha de artigos da PubMed, da Semantic Scholar e da MedRxiv, remoção de duplicados e de artigos inválidos |
| 2 | `src/02_NER` | Extração e normalização de entidades biomédicas (MER/MERPy, com Stanza como alternativa) |
| 3 | `src/03_DATASET` | Construção do conjunto de dados de interações autor–entidade |
| 4 | `src/04_KB` | Base de conhecimento semântica com similaridade Resnik, Lin e Jiang-Conrath (ontologias DOID, HPO, GO e ChEBI) e similaridade estrutural (Morgan e Tanimoto) para a ChEBI, e enriquecimento do conjunto de dados |
| 5 | `src/05_CONTENTBASED` | Recomendação baseada em conteúdo (TF-IDF e SVD truncada) |
| 6 | `src/06_COLLABORATIVE` | Filtragem colaborativa (BPR, WMF e CDAE), *ensemble*, linhas de base (ItemKNN, MostPop e Random) e conversão das entidades recomendadas em artigos |

São usadas quatro imagens Docker (pré-KB, pós-KB, conteúdo e colaborativa) e um contentor MySQL 8.0 para as tabelas de similaridade da fase 4.

### Requisitos

- **Sistema operativo:** Linux, macOS ou Windows com WSL 2.
- **Docker** (Docker Engine 20.10 ou superior) com permissão para criar redes, contentores e imagens.
- **Python 3.9 ou superior** no computador anfitrião, apenas para o lançador `run_2.py`. As dependências de cada fase são instaladas dentro das imagens Docker, a partir dos ficheiros `requirements_*.txt` de cada pasta em `services/`.
- **Memória e processador:** os contentores têm limites de recursos definidos no código. A fase 4 usa até 16 GB de RAM e 8 CPUs, e a fase 6 até 16 GB e 4 CPUs. Recomenda-se uma máquina com pelo menos 32 GB de RAM e 8 núcleos.
- **Acesso à Internet** para as APIs da PubMed (NCBI Entrez), da Semantic Scholar e da MedRxiv, para o descarregamento das ontologias e para a obtenção dos SMILES da ChEBI.
- **Endereço de e-mail** válido, exigido pela NCBI para utilizar a API Entrez.

Principais bibliotecas usadas dentro das imagens: `pandas`, `numpy`, `scipy`, `scikit-learn`, `implicit` (0.7.0), `tensorflow`, `merpy`, `stanza`, `nltk`, `langdetect`, `biopython`, `rdflib`, `ssmpy`, `bioservices`, `rdkit`, `mysql-connector-python`, `SQLAlchemy`, `matplotlib` e `tqdm`.

### Execução

#### 1. Configurar o projeto

Edite o ficheiro `config/config.ini` e ajuste, pelo menos, os seguintes parâmetros.

| Secção | Parâmetro | Descrição |
|---|---|---|
| `[EMAIL]` | `email` | O seu e-mail, exigido pela API Entrez da NCBI |
| `[SEARCH]` | `start_date`, `end_date` | Intervalo de datas da pesquisa, no formato `AAAA/MM/DD` |
| `[SEARCH]` | `article_limit_pubmed`, `article_limit_semantic_scholar` | Número máximo de artigos por fonte |
| `[DATABASE]` | `password` | Palavra-passe do MySQL |
| `[PARAMETERS]` | `random_state` | Semente de reprodutibilidade (42 por omissão) |

#### 2. Executar o *pipeline*

```bash
python3 run.py
```

Surge um menu interativo com as fases 0 a 6 e as opções **Executar todas as fases**, **Imprimir arquitetura do projeto**, **Limpar ambiente Docker** e **Sair**. Na primeira execução de cada fase, as imagens Docker são construídas a partir de `services/`.

#### 3. Obtenção dos SMILES (fase 4)

A similaridade estrutural da ChEBI (Morgan e Tanimoto) precisa dos SMILES de cada composto. A fase 4 obtém-nos automaticamente e guarda-os na cache `data/chebi_smiles_cache.csv`. Se não for possível obtê-los diretamente, é preciso executar o script alternativo.

```bash
python3 src/04_KB/SMILES/ver7_fetch_chebi_smiles.py
```

Depois, volte a executar a fase 4 no menu do `run.py`.

#### 4. Resultados

Os resultados ficam em `data/results/`, com uma subpasta por fase, incluindo logs, métricas em JSON e CSV, e gráficos. As cópias de segurança da base de conhecimento ficam em `data/backup/`.

### Licença

Consulte o ficheiro [`LICENSE.txt`](./LICENSE.txt).



<p align="right"><a href="#top">↑ Voltar ao topo</a>