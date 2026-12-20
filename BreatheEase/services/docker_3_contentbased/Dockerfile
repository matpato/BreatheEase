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

FROM python:3.9-slim
# FROM python:3.9-slim as base

# Definir diretoria de trabalho e variáveis de ambiente
WORKDIR /app

# Definir variáveis de ambiente para UTF-8
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8
ENV PYTHONUTF8 1
ENV PYTHONIOENCODING UTF-8
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app

# 1. Instalar dependências do sistema
# RUN apt-get update && apt-get install -y \
#     gcc \
#     g++ \
#     && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    gawk \
    wget \
    curl \
    git \
    build-essential \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Copiar requirements e config
COPY services/docker_3_contentbased/requirements_5_contentbased.txt .
COPY ./config/ ./config/

# 3. Atualizar pip e instalar dependência
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements_5_contentbased.txt

# 7. Copiar estrutura do projeto
# COPY . .
COPY ./src/ ./src/
COPY ./utils/ ./utils/
COPY ./services/ ./services/

# 4. Criar um utilizador não-root com diretoria home
RUN groupadd -r appuser && \
    useradd -r -m -g appuser appuser && \
    mkdir -p /home/appuser && \
    chown -R appuser:appuser /home/appuser && \
    chown -R appuser:appuser /app

# 5. Definir variável HOME
ENV HOME=/home/appuser

# 6. recursos do NLTK
RUN python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# 8. Criar diretorias para dados persistentes
# RUN mkdir -p logs data cache

# RUN mkdir -p /app/data /app/logs /app/cache && \
#     chmod -R 777 /app/data /app/logs /app/cache && \
#     chown -R appuser:appuser /app/data /app/logs /app/cache

# RUN mkdir -p /app/data && \
    # chmod -R 777 /app/data && \
    # chown -R appuser:appuser /app/data

RUN mkdir -p /app/data && \
    chmod -R 777 /app/data

# 9. Declarar volumes para dados persistentes
# VOLUME ["/app/data", "/app/logs", "/app/cache"]
VOLUME ["/app/data"]

# 10. Mudar para usuário não-root
USER appuser

# 11. Comando para manter o container ativo
CMD ["sh", "-c", "echo 'Container CONTENTBASED pronto para execução de comandos' && tail -f /dev/null"]