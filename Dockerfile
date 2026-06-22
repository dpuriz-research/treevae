# Container for the TreeRatioVAE EDA dashboard.
# Build:  docker build -t treevae-dash .
# Run:    docker run -p 8501:8501 \
#           -v "$PWD/curatedMetagenomicData_output:/app/curatedMetagenomicData_output" \
#           -v "$PWD/hmc_data:/app/hmc_data" treevae-dash
FROM python:3.11-slim

WORKDIR /app

# System deps for ete3 / numpy wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential && rm -rf /var/lib/apt/lists/*

COPY dashboard/requirements.txt /app/dashboard/requirements.txt
RUN pip install --no-cache-dir -r dashboard/requirements.txt

# Source the dashboard needs (model tree utilities + the app itself).
COPY src/ /app/src/
COPY dashboard/ /app/dashboard/
COPY assets/metaphlan3_tree.nwk /app/assets/metaphlan3_tree.nwk
COPY .streamlit/ /app/.streamlit/

# Data dirs (curatedMetagenomicData_output/, hmc_data/) are mounted at runtime.
EXPOSE 8501
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1
ENTRYPOINT ["streamlit", "run", "dashboard/app.py", \
            "--server.port=8501", "--server.address=0.0.0.0"]
