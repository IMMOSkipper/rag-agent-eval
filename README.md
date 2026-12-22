# rag-agent-eval

一个基于 FastAPI + Celery + Redis 的大模型应用实践项目，用于验证 RAG 检索增强、Agent 工具调用（Function Calling）、异步任务队列与 SSE 进度推送的工程化落地，并附带一套可重复执行的评测体系。

## 技术栈

- **后端框架**：Python 3.10+、FastAPI、Celery、Redis
- **RAG 编排**：LangChain、ChromaDB（cosine）、BAAI/bge-small-zh-v1.5（Embedding）、BAAI/bge-reranker-base（Rerank）
- **大模型**：OpenAI 兼容接口，通过环境变量切换模型
- **部署与评测**：Docker Compose、Ragas（LLM-as-a-Judge）

## 已实现的核心功能

### 1. 异步调度与流式交互

- 文档解析与向量化通过 Celery 异步解耦，上传接口立即返回 `task_id`，避免阻塞请求链路。
- Agent 的执行状态与步骤进度通过 SSE 实时推送，使用 `asyncio.to_thread` 包装同步 Celery 查询，避免阻塞事件循环。

### 2. 两阶段检索与防幻觉

- **粗排**：Chroma 向量检索（显式指定 cosine 距离），配合阈值过滤低相关片段。
- **精排**：引入 CrossEncoder（BGE Reranker）对候选片段二次打分，取 top3 送入 Prompt。
- **兜底**：Prompt 强约束 + 检索为空时直接拒答，不调用大模型，抑制幻觉。

### 3. Agent 工作流与记忆管理

- 基于标准 Function Calling 与 JSON Schema 实现工具路由（天气查询 + 本地知识库），采用多步循环：决策 → 调用工具 → 观察结果 → 再决策。
- 支持并行工具调用，逐个回填 `tool` 消息，保证 `tool_call_id` 一一对应。
- 通过 Redis 维护多轮对话上下文，截断时按完整轮次切分，避免出现悬空的 `tool` 消息。
- 使用 Pydantic 校验工具入参，Tenacity 处理可重试的网络异常。

### 4. 工程化与安全防御

- **并发控制**：Worker 使用单进程池（`--pool=solo`），避免多个进程各自加载 Embedding 与 Rerank 模型导致内存翻倍。
- **文件安全**：`basename` + 扩展名白名单拦截路径穿越；仅接收 `.md` / `.txt`，单文件限制 10MB。
- **写入可靠性**：临时文件 + `os.replace` 原子替换，避免写入中断产生半截文件。
- **幂等去重**：写入临时文件时流式计算 MD5，重复文件直接拒绝并清理；配合 Redis `SETNX` 原子占位，防止并发重复入库。文件名前缀为 8 位随机串（非内容哈希），同一文件重传会生成新文件名，去重依赖 MD5 判定。
- **熔断机制**：Agent 执行配置最大步数（5 步）与超时（60 秒）双重限制，同时为每次模型调用设置独立超时。

### 5. 自动化评测体系

- 引入 Ragas，使用 8 道自建题做冒烟（6 道可回答 + 2 道拒答），不作为质量指标。
- 外层 **3 次重采样**计算均值与标准差，降低 LLM-as-a-Judge 的随机性。
- 另建 Agent 专用评测，覆盖工具选择准确率、步数合规率、事实命中率与越界拒答率。

## 评测结果

最近一次运行（3 次重采样）：

| 指标 | 均值 | 有效样本 |
|---|---|---|
| Faithfulness | 0.95 | n=5 |
| Answer Relevancy | 0.94 | n=5 |
| Context Precision | 1.00 | n=5 |
| Context Recall | 1.00 | n=5 |
| 拒答准确率 | 2/2 | n=2 |

> 说明：当前测试集规模较小且语料单一，检索几乎必然命中，Context 指标接近饱和；拒答题仅 2 条，统计意义有限。上表用于回归对比，不代表通用场景下的绝对水平。

## 检索设计

| 环节 | 参数 | 说明 |
|---|---|---|
| 切块 | 400 字符 / 80 重叠 | 控制在 bge 的 512 token 上限内 |
| 粗排 | top5 | `similarity_search_with_score`，cosine 距离 |
| 阈值 | `THRESHOLD = 0.5` | 距离上限，等价余弦相似度 ≥ 0.5 |
| 精排 | top3 | BGE Reranker 二次排序 |

> Chroma 的 cosine 空间返回 `1 - 余弦相似度`，值越小越相关。阈值是对距离的上限约束。

## 接口说明

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/api/upload` | 上传文档，返回 `task_id` |
| POST | `/api/chat` | 同步问答，返回答案与引用片段 |
| POST | `/api/agent` | 异步 Agent，返回 `task_id` |
| GET | `/api/task/{task_id}` | 查询任务状态 |
| GET | `/api/agent/stream/{task_id}` | SSE 推送执行进度 |

## 快速开始

1. 配置 `.env`（填入 API Key 与 Base URL）。
2. 启动服务：

```bash
docker compose up -d --build
```

3. 访问接口文档：`http://127.0.0.1:8000/docs`

4. 上传文档：

```bash
curl -X POST http://127.0.0.1:8000/api/upload \
  -F "file=@你的文件.md"
```

5. 执行评测（评测依赖不在主依赖中，需先安装 `requirements-dev.txt`）：

```bash
pip install -r requirements-dev.txt
python3 eval/run_eval.py
python3 eval/run_agent_eval.py
```

## 评测

评测集来自公开数据集 [RGB](https://github.com/chen700564/RGB)（`zh_refine`），按固定 seed 抽样：
100 道可答题 + 20 道不可答题，语料库去重后 2795 个段落。
`chunk_id` 由段落文本的 SHA-1 生成，与写入顺序无关，结果可复现。

```bash
mkdir -p eval/data/rgb
curl -L -o eval/data/rgb/zh_refine.json \
  https://raw.githubusercontent.com/chen700564/RGB/master/data/zh_refine.json
```

检索指标以段落级 gold 为准；MRR 按 top-10 计算（线上实际只取 top-3 拼上下文）。

| 配置 | Hit@1 | MRR@10 | 拒答召回 | 误拒率 |
|---|---|---|---|---|
| A 向量检索 top5 | 0.74 | 0.833 | 0 | 0 |
| B A + 距离阈值 0.5 | 0.74 | 0.833 | 0 | 0 |
| C 向量 top20 + CrossEncoder 精排 top3 | **0.92** | **0.957** | 0 | 0 |
| D C + BM25 混合召回（RRF） | 0.90 | 0.947 | 0 | 0 |

> 口径说明：
> - C、D 两组不启用距离阈值，只做候选截断与精排；
> - Hit@3 接近饱和（每题 gold 平均 8.8 段，命中任意一段即算正确），故以 Hit@1 与 MRR@10 为主指标；
> - 拒答两列为检索层口径——top-k 全部被阈值过滤即视为拒答，不代表生成层的拒答表现。

三点结论：

1. **精排带来 18 个点的提升**（Hit@1 0.74 → 0.92）。向量粗排只保证"主题相关"，
   精排才把真正含答案的段落顶到第一位，这是两阶段检索的核心价值。
2. **混合召回在这份语料上是负向的**（-2pp）。BM25 的 top-20 中平均有 27% 是向量检索未召回的段落，
   但这些候选以关键词字面重叠为主，语义相关性弱，精排后既没赢过纯向量候选，
   还在个别题目上挤掉了正确段落。加组件不等于涨指标。
3. **距离阈值无法承担拒答职责**。阈值取 0.35~0.45 时确有段落被滤掉，但未改变任一题的 top-1
   命中，也未清空任何一道题的候选，因此 Hit@1 与拒答召回都不变；0.50 则一条都不会被过滤，
   因为全部候选的距离都小于 0.5。压到 0.30 才出现整题被拒，召回 10%，同时引入 3% 的误拒。原因是可答题与不可答题的 top-1 距离高度重叠
   （中位数 0.205 vs 0.234；可答 0.065~0.322，不可答 0.132~0.347）——
   不可答的问题依然能检索到主题相近的段落。

### 已知失效模式

- 主题相似但事实不可回答时，余弦距离不可区分，需要 rerank 分数阈值或 LLM 判定；
- 数据集为新闻语料，段落较长且主题集中，相似度分布整体偏高，阈值需按语料重新标定；
- 生成侧指标（Faithfulness 等）尚未接入该评测集，当前仅覆盖检索层。

数据来源见 `eval/data/README.md`（CC BY-NC-SA 4.0）。

## 项目边界与后续规划

- 当前 Agent 评测采用硬编码判定，后续计划引入 LangSmith 等工具做全链路 Trace。
- 当前 Worker 并发受限，未来考虑将 Embedding 与 Rerank 剥离为独立的 Model Serving 服务。
- 评测目前只覆盖检索层；生成侧质量（Faithfulness、答案正确性）与信息整合评估待补，`zh_int` 子集尚未使用。
- CI（GitHub Actions）与容器内集成测试待补充。

## 已知限制

- 自建 8 题集只做冒烟回归，不作为质量指标；公开集评测仅覆盖检索层，生成侧指标未接入。
- 单机 CPU 部署，Celery 使用 `--pool=solo`，入库任务串行执行。
- SSE 单连接最长 180 秒，可通过 `SSE_MAX_ROUNDS` 调整。
- Ragas 的 judge 与生成模型相同，存在自评偏好，待切换独立模型。

## 目录结构

```text
rag-agent-eval/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI 入口与路由
│   ├── config.py         # pydantic-settings 配置入口
│   ├── models.py         # Embedding / Reranker 单例
│   ├── ingest.py         # 文档解析、切块、入库
│   ├── retrieve.py       # 粗排 + 阈值 + 精排
│   ├── generate.py       # Prompt 与答案生成
│   ├── agent.py          # Function Calling 循环
│   └── celery_app.py     # Celery 配置
├── tests/
│   ├── conftest.py
│   ├── test_agent.py
│   ├── test_api_chat.py
│   ├── test_config.py
│   ├── test_generate.py
│   ├── test_retrieve.py
│   ├── test_sse.py
│   ├── test_tasks.py
│   └── test_upload.py
├── data/docs/            # 原始文档与入库副本
├── eval/
│   ├── questions.jsonl
│   ├── ragas_report.json
│   ├── run_eval.py
│   ├── run_agent_eval.py
│   ├── build_dataset.py      # RGB 抽样与评测集构建
│   ├── index.py              # 评测向量索引（eval/chroma）
│   ├── retrieval.py          # 四组检索配置与 BM25/RRF
│   ├── metrics.py            # Hit@k / MRR / coverage
│   ├── run_ablation.py       # 消融与阈值扫描
│   ├── data/                 # 抽样产物（原始 RGB 不入库）
│   └── results/              # ablation.csv
├── chroma_db/            # 向量库持久化目录（运行后生成）
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── README.md
```
