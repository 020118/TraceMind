.PHONY: help dev dev-down dev-frontend build-frontend prod prod-down test bench ab-eval

DOCKER ?= docker
COMPOSE ?= $(DOCKER) compose
IMAGE ?= myagent-tracemind:latest

help: ## 显示可用命令
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

dev: ## 启动热重载开发环境（改 Python 自动 reload，免 rebuild）
	$(COMPOSE) -f docker-compose.dev.yml up -d

dev-logs: ## 查看开发环境实时日志
	$(COMPOSE) -f docker-compose.dev.yml logs -f tracemind

dev-down: ## 停止开发环境
	$(COMPOSE) -f docker-compose.dev.yml down

dev-frontend: ## 启动 Vite 前端热更新服务（HMR 毫秒级生效）
	npm --prefix frontend run dev

build-frontend: ## 本地构建前端静态产物到 frontend/dist
	npm --prefix frontend run build

prod: ## 构建并启动生产加固容器
	$(COMPOSE) up -d --build

prod-down: ## 停止生产容器
	$(COMPOSE) down

test: ## 在 Docker 镜像内运行全量 pytest 回归测试
	$(DOCKER) run --rm -v "$(CURDIR):/app" -w /app $(IMAGE) python -m pytest -q

bench: ## 运行 5 维量化基准评测
	$(DOCKER) run --rm -v "$(CURDIR):/app" -w /app $(IMAGE) python eval/benchmark_suite.py

ab-eval: ## 运行优化前后（Before vs After）A/B 量化对比评测
	$(DOCKER) run --rm -v "$(CURDIR):/app" -w /app $(IMAGE) python eval/ab_comparison_eval.py
