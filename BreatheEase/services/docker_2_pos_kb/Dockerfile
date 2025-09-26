FROM python:3.9-slim

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*
 
# Definir diretório de trabalho e variáveis de ambiente
WORKDIR /app
# ENV PYTHONPATH=/app
# ENV PYTHONPATH=/app:/app/DiShIn
ENV PYTHONPATH=/app:/usr/local/lib/python3.9/site-packages
ENV PYTHONFAULTHANDLER=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Definir variáveis de ambiente para UTF-8
ENV LANG C.UTF-8
# ENV LANG=C.UTF-8
ENV LC_ALL C.UTF-8
# ENV LC_ALL=C.UTF-8
ENV PYTHONUTF8 1
# ENV PYTHONUTF8=1
ENV PYTHONIOENCODING UTF-8
# ENV PYTHONIOENCODING=UTF-8

# Definir variável HOME
# ENV HOME=/home/appuser

# Copiar requirements e config
COPY services/docker_2_pos_kb/requirements_4_kb.txt .
COPY ./config/ ./config/

# Atualizar pip e instalar requirements
# RUN pip install --upgrade pip
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements_4_kb.txt

# Dependências MySQL já estão no requirements.txt:
# mysql-connector-python==8.3.0, pymysql==1.1.0, SQLAlchemy==2.0.29

# Instalar ssmpy sem dependências
RUN pip install --no-deps ssmpy==0.2.7

# Corrigir o erro no ssmpy (g.load -> g.parse)
RUN sed -i 's/g\.load(/g.parse(/' /usr/local/lib/python3.9/site-packages/ssmpy/semanticbase.py

# Clonar e configurar DiShIn
RUN git clone https://github.com/lasigeBioTM/DiShIn.git && \
    cd DiShIn && \
    # Remover 'sqlite3' das dependências no setup.py
    sed -i "s/'sqlite3',//" setup.py && \
    # Corrigir bug do ssmpy dentro do DiShIn
    sed -i 's/g\.load(/g.parse(/' ssmpy/semanticbase.py && \
    # Instalar em modo desenvolvimento para garantir que fica acessível
    # pip install -e . && \
    cd ..

# Instalar DiShIn sem dependências
RUN pip install --no-deps ./DiShIn

# IMPORTANTE: Verificar instalação e adicionar ao PYTHONPATH
RUN python -c "import ssmpy; print('✓ ssmpy instalado em:', ssmpy.__file__)" && \
    python -c "import DiShIn; print('✓ DiShIn instalado em:', DiShIn.__file__)" && \
    python -c "from DiShIn.ssmpy import light_similarity; print('✓ DiShIn.ssmpy importação OK')"

# mesma correção para ssmpy dentro do DiShIn
# RUN sed -i 's/g\.load(/g.parse(/' /usr/local/lib/python3.9/site-packages/DiShIn/ssmpy/semanticbase.py

# Instalar SQLAlchemy separadamente (caso necessário)
# RUN pip install --no-cache-dir SQLAlchemy==2.0.29

# Criar diretório para dados
RUN mkdir -p /app/data && chmod 777 /app/data

# Copiar estrutura do projeto
COPY ./src/ ./src/
COPY ./utils/ ./utils/
COPY ./services/ ./services/

# Atualizar PATH para incluir binários locais
# ENV PATH="/root/.local/bin:${PATH}"

# Copiar estrutura do projeto (gerenciado pelo run.py via volumes)
# COPY será feito via volumes pelo run_container_command

# Definir pontos de montagem para dados persistentes
VOLUME ["/app/data", "/app/config"]

# Script de verificação da instalação
# RUN python -c "import ssmpy; print('✓ ssmpy instalado em:', ssmpy.__file__)"

# RUN python -c "import ssmpy; print('✓ ssmpy instalado em:', ssmpy.__file__)" && \
    # python -c "import mysql.connector; print('✓ MySQL connector disponível')" && \
    # python -c "import sqlalchemy; print('✓ SQLAlchemy versão:', sqlalchemy.__version__)"

# Manter container ativo para execução de comandos pelo run.py
CMD ["tail", "-f", "/dev/null"]