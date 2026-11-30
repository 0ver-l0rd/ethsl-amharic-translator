# The trainer as a Hugging Face Docker Space. scripts/deploy_trainer.py copies this file to the
# root of the folder it uploads, next to src/, scripts/, module2_finetune/ and trainer/.
FROM python:3.12-slim

# MediaPipe and OpenCV need these system libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN chown user:user /home/user/app

COPY --chown=user trainer/requirements.txt trainer/requirements.txt
RUN pip install --no-cache-dir -r trainer/requirements.txt

COPY --chown=user . .
USER user

# One CPU thread per model: the Space has 2 CPUs, more than os.cpu_count() would suggest
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg ETHSL_TRAIN_THREADS=1 ETHSL_LOSO_PARALLEL=2 PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn trainer.main:app --host 0.0.0.0 --port ${PORT}"]
