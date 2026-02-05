# 使用我们预先构建好的基础镜像
# 请确保 ARG BASE_IMAGE 传入了正确的镜像地址
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

WORKDIR /app
COPY sources/api.py /app/api.py

EXPOSE 8080
CMD sh -c "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080}"
