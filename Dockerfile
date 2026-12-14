# ============================================================================
# 《资治通鉴》企业管理知识库 · 多阶段 Dockerfile（省体积版）
# ----------------------------------------------------------------------------
# 省体积思路：
#   阶段1(builder) 只负责把运行依赖(numpy)装进一个 venv，随后丢弃 pip 缓存、
#   __pycache__ 等构建中间产物；
#   阶段2(runtime) 只复制「venv + 应用代码/数据」，不复制 pip、缓存、构建层，
#   最终镜像只剩 python 运行时 + numpy + 标准库 + 数据文件。
#
# 关键：venv 在两个阶段都用同一路径 /opt/venv，保证拷贝后解释器与脚本路径不失效。
# ============================================================================

# ---- 阶段 1：构建器（只装依赖，不进入最终镜像）----
FROM python:3.13-slim AS builder
WORKDIR /build

# 用 venv 隔离依赖，仅安装 requirements.txt（当前只有 numpy）
RUN python -m venv /opt/venv
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt \
    && find /opt/venv -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true

# ---- 阶段 2：运行时（最终镜像）----
FROM python:3.13-slim AS runtime
WORKDIR /app

# PATH 指向 venv，让 CMD 中的 python 使用 venv；关闭 .pyc 写入可减小层体积
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8765

# 只复制 venv（含 numpy），不带 pip/缓存/构建工件
COPY --from=builder /opt/venv /opt/venv

# 复制业务源码与数据（.dockerignore 已排除密钥/备份/缓存/README）
COPY . .

EXPOSE 8765
CMD ["python", "server.py"]
