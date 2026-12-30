FROM mambaorg/micromamba:2-debian12-slim
RUN micromamba install -y -n base -c conda-forge python=3.12 pytorch-cpu=2.9.1 numpy \
    && micromamba clean -afy
ENV PATH=/opt/conda/bin:$PATH PYTHONPATH=/app PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
COPY src/gpushare /app/gpushare
COPY examples/ /app/
CMD ["python", "/app/train.py"]
