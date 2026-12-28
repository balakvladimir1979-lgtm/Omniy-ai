FROM postgres:18-alpine
RUN apk add --no-cache python3 py3-pip py3-boto3
WORKDIR /backup
COPY backup.py /backup/backup.py
CMD ["python3", "/backup/backup.py"]
