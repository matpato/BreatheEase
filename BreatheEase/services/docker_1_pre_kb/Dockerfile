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

# ==================== IMAGEM BASE ====================
# FROM python:3.11-slim
FROM python:3.11.9-slim as base

# Definir variáveis de ambiente para UTF-8
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8
ENV PYTHONUTF8 1
ENV PYTHONIOENCODING UTF-8
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 1. Instalar dependências do sistema
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    # apt-get install -y --no-install-recommends gcc python3-dev && \
    # gawk wget curl build-essential && \
    gawk wget curl git build-essential libsqlite3-dev && \
    rm -rf /var/lib/apt/lists/*

# 2. Copiar apenas o essencial para construção
# COPY ./services/docker_1_pre_kb /app/requirements
# COPY ./services/docker_1_pre_kb/*.txt /app/requirements/
COPY services/docker_1_pre_kb/requirements_base_pre_kb.txt .
COPY ./config/ ./config/

# Argumento para requerimentos
# ARG REQUIREMENTS

# 3. Instalar dependências especificadas
# RUN if [ -n "$REQUIREMENTS" ]; then \
#         echo "$REQUIREMENTS" | tr ',' '\n' | while read req; do \
#             echo "Instalando dependências de $req"; \
#             pip install --no-cache-dir -r "/app/requirements/$req"; \
#         done; \
#     fi

# 4. Atualizar pip e instalar dependências essenciais
# RUN pip install --no-cache-dir --upgrade pip

# 3. Atualizar pip e Instalar requerimentos basicos
RUN pip install --no-cache-dir --upgrade pip && \
    # pip install --no-cache-dir -r /app/requirements/requirements_base_pre_kb.txt
    pip install --no-cache-dir -r requirements_base_pre_kb.txt


# 5. Criar um usuário não-root com diretoria home
RUN groupadd -r appuser && \
    useradd -r -m -g appuser appuser && \
    mkdir -p /home/appuser && \
    chown -R appuser:appuser /home/appuser

# 6. Definir variável HOME
ENV HOME=/home/appuser


# 4. Copiar o resto do código
# COPY ./config/ ./config/
COPY ./src/ ./src/
COPY ./utils/ ./utils/
COPY ./services/ ./services/

# 5. Configurar ambiente
# ENV PYTHONPATH=/app
ENV PYTHONPATH=/app \
    PATH="/root/.local/bin:${PATH}"

# 6. Criar diretoria para dados
RUN mkdir -p /app/data && chmod 777 /app/data

# 7. Declarar volume
VOLUME ["/app/data"]

# 8. Comando para manter o container ativo
CMD ["sh", "-c", "while true; do sleep 3600; done"]

# 9. Ponto de entrada padrão (pode ser sobrescrito)
# CMD ["python", "run.py"]