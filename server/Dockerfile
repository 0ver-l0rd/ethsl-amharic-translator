# The recognition server as a Hugging Face Docker Space. scripts/deploy_server.py copies
# this file to the root of the folder it uploads, next to app/, src/, server/ and data/.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user server/requirements.txt server/requirements.txt
RUN pip install --no-cache-dir -r server/requirements.txt

COPY --chown=user . .
USER user

ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
