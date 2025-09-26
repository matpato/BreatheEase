FROM python:3.9-slim

# Definir diretório de trabalho e variáveis de ambiente
WORKDIR /app

# Definir variáveis de ambiente para UTF-8
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8
ENV PYTHONUTF8 1
ENV PYTHONIOENCODING UTF-8
ENV PYTHONUNBUFFERED 1
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONPATH /app

# Variáveis específicas para TensorFlow
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION python
ENV TF_CPP_MIN_LOG_LEVEL 2
ENV TF_FORCE_GPU_ALLOW_GROWTH true
ENV TF_GPU_ALLOCATOR cuda_malloc_async

# 1. Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    gawk \
    wget \
    curl \
    git \
    build-essential \
    libsqlite3-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 2. Copiar requirements e config
COPY services/docker_4_collaborative/requirements_6_collaborative.txt .
COPY ./config/ ./config/

# 3. Atualizar pip e instalar dependências com compatibilidade
RUN pip install --no-cache-dir --upgrade pip && \
    # pip install --no-cache-dir \
    # numpy==1.23.5 \
    # scipy==1.10.1 && \
    pip install --no-cache-dir -r requirements_6_collaborative.txt

# 4. Instalar implicit com build otimizado
RUN pip install --no-cache-dir --force-reinstall --no-binary implicit implicit==0.7.0

# # 5. Verificar instalações críticas
# RUN python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} instalado')" && \
#     python -c "import implicit; print('Implicit instalado')" && \
#     python -c "import lightfm; print('LightFM instalado')" && \
#     python -c "import pandas as pd; print(f'Pandas {pd.__version__} instalado')"

# 6. Copiar estrutura do projeto
COPY ./src/ ./src/
COPY ./utils/ ./utils/
COPY ./services/ ./services/

# 7. Criar diretórios necessários
RUN mkdir -p /app/data && \
    mkdir -p /app/data/results/06_collaborative && \
    chmod -R 777 /app/data

# 8. Criar usuário não-root
RUN groupadd -r appuser && \
    useradd -r -m -g appuser appuser && \
    chown -R appuser:appuser /app

# 9. Definir variável HOME
ENV HOME=/home/appuser

# 10. Mudar para usuário não-root
USER appuser

# 11. Declarar volumes para dados persistentes
VOLUME ["/app/data"]

# 12. Comando para manter o container ativo
CMD ["sh", "-c", "echo 'Container COLLABORATIVE pronto para execução de comandos' && tail -f /dev/null"]