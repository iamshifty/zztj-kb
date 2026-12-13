FROM python:3.13-slim

WORKDIR /app

# 只装运行期依赖：numpy（其余均为 Python 标准库）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 业务源码与数据（.dockerignore 已排除密钥/备份/缓存）
COPY . .

ENV PORT=8765
EXPOSE 8765

CMD ["python", "server.py"]
