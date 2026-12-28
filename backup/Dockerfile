FROM postgres:18-alpine
RUN apk add --no-cache python3 py3-pip
WORKDIR /backup
COPY requirements.txt /backup/requirements.txt
RUN pip3 install --no-cache-dir --break-system-packages -r /backup/requirements.txt
COPY backup.py /backup/backup.py
CMD ["python3", "/backup/backup.py"]
