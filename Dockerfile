FROM python:3.9-slim

WORKDIR /code

# Gereksinimleri kopyala ve yükle
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Uygulama kodlarını kopyala
COPY ./app /code/app

# Uvicorn ile servisi 7001 portunda başlat
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7001"]