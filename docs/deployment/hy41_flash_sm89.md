# HY4.1-Flash INT4 SM89 (8×RTX 4090 48 GB) 部署与吞吐压测指南

本文档汇总 `tencent/Hy4.1-flash-INT4` 在 **SM89（RTX 4090 48 GB）** 上使用自定义镜像
`ghcr.io/asougi85/vllm-hy41-sm89:hy41-flash` 的完整 Docker 启动命令（含 DFly2.1 推测解码、
LMCache 512 GB L1 缓存、`fp8_ds_mla` KV、`hy_v4` 工具/思考解析器与 `--reasoning-effort-map`），
以及使用 vLLM 内置 `vllm bench serve` 的标准化压测指令。

---

## 1. 启动前检查

1. **检查 `/dev/shm` 容量（DP > 1 时必须 `>= 150 GB`）**
   DP 多实例通过 `/dev/shm` 共享 127 GB Engram 权重表，避免每副本重复占用主机内存：
   ```bash
   df -h /dev/shm
   # 如空间不足，可临时扩容（示例 200G）：
   sudo mount -o remount,size=200G /dev/shm
   ```
2. **确认模型路径与物理卡号**
   - 下文默认模型目录挂载为 `/data/models/Hy4.1-flash-INT4` → 容器内 `/models/Hy4.1-flash-INT4`。
   - 下文 `CUDA_VISIBLE_DEVICES` 已按实机拓扑填好：**满速卡 `0, 2, 5, 6`（PCIe 4.0 x16/x8）**、**降速卡 `1, 3, 4, 7`（PCIe 4.0 x1）**，可直接复制使用。

---

## 2. 启动 LMCache Standalone（512 GB L1，共用）

直接复用同一个 `ghcr.io/asougi85/vllm-hy41-sm89:hy41-flash` 镜像改 `--entrypoint lmcache` 启动，
确保服务端与客户端同为 `lmcache >= 0.6.0rc2`（**必须指定 `--eviction-policy LRU`**）：

```bash
docker run -d --name lmcache-server --restart unless-stopped \
  --gpus all \
  --ipc=host \
  --network=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint lmcache \
  ghcr.io/asougi85/vllm-hy41-sm89:hy41-flash \
  server \
  --host 127.0.0.1 \
  --port 5555 \
  --l1-size-gb 512 \
  --eviction-policy LRU
```

---

## 3. vLLM 启动命令（两套拓扑对比）

> 切换拓扑测试时，保持 `lmcache-server` 运行，只需停掉一个 `vllm-hy41-*` 容器再起另一个即可。

### 方案一：`PP=8, DP=1`（无 EP、无 DFly2.1，混合 1x 慢卡长文本 Prefill / 高并发压测推荐）

- 零 EP All-to-All 通信，彻底避开 1x 慢卡上的高频集合同步瓶颈；
- **重要限制**：HY4.1-Flash 的 DFly2.1 硬性要求 `dfly_target_kv_layers=[25, 29, 33, 37, 41]`（后 17 层）全部位于最后一个 PP stage，因此 `PP=8` 均衡切分（`6,6,6,6,5,5,5,3`）**不可开启 `--speculative-config` DFly**（保留 DFly 请用下方方案二 `PP=2 + 25,17`）；
- `VLLM_PP_LAYER_PARTITION=6,6,6,6,5,5,5,3`：给最后一级 `PP7` 少分目标层以平衡 `lm_head`；
- 满速卡放在首尾重负载段 `PP0/PP1`（Embed/Vision/Engram）与 `PP6/PP7`（`lm_head`），同时将 `{0,1,2,3}` 与 `{4,5,6,7}` 各自聚在同一半区减少跨 NUMA 跳转（`CUDA_VISIBLE_DEVICES=0,2,1,3,4,7,5,6`）；
- `DP=1` 下 `--max-num-seqs 64` 以保证 32+ 并发不排队。

```bash
docker run -d --name vllm-hy41-pp8 --restart unless-stopped \
  --gpus all \
  --ipc=host \
  --network=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /data/models:/models:ro \
  -e CUDA_VISIBLE_DEVICES=0,2,1,3,4,7,5,6 \
  -e VLLM_PP_LAYER_PARTITION=6,6,6,6,5,5,5,3 \
  -e TORCH_DIST_USE_NCCL2=0 \
  -e VLLM_SM89_FP8_PREFILL_TRITON=0 \
  -e NCCL_P2P_DISABLE=0 \
  -e NCCL_IB_DISABLE=1 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  ghcr.io/asougi85/vllm-hy41-sm89:hy41-flash \
  /models/Hy4.1-flash-INT4 \
  --served-model-name Hy4.1-flash-INT4 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_ds_mla \
  --data-parallel-size 1 \
  --pipeline-parallel-size 8 \
  --tensor-parallel-size 1 \
  --max-model-len 524288 \
  --max-num-batched-tokens 2048 \
  --long-prefill-token-threshold 2048 \
  --long-prefill-token-threshold-adaptive \
  --pp-microbatch-min-tokens 2048 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555,"lmcache.mp.mq_timeout":30}}' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --reasoning-effort-map '{"none":"no_think","minimal":"no_think","low":"high","medium":"high","high":"high","xhigh":"high"}'
```

### 方案二：`PP=2, DP=4, EP=4`（含 DFly2.1 + 快慢交替 + `25,17` 层划分）

- vLLM 在 `DP=4, PP=2` 下按 DP 外层、PP 内层编排，`EP=4` 通信组为偶数卡 `{0,2,4,6}`（PP0）与奇数卡 `{1,3,5,7}`（PP1）；
- 通过快慢交替 `CUDA_VISIBLE_DEVICES=0,1,2,3,5,4,6,7` 将 4 张满速卡 `{0,2,5,6}` 全聚在偶数位 `PP0` 扛 25 层满速 EP，4 张 1x 慢卡 `{1,3,4,7}` 全聚在奇数位 `PP1` 只扛 17 层慢速 EP + 5 层 DFly；且 `(0,1)/(2,3)/(5,4)/(6,7)` 每组 PP 配对就近同 NUMA、4 条 DP 通道速度完全对称；
- `--max-num-seqs 16` 为单 DP 并发上限，4 DP 合计上限 64。

```bash
docker run -d --name vllm-hy41-pp2 --restart unless-stopped \
  --gpus all \
  --ipc=host \
  --network=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v /data/models:/models:ro \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,5,4,6,7 \
  -e VLLM_PP_LAYER_PARTITION=25,17 \
  -e TORCH_DIST_USE_NCCL2=0 \
  -e VLLM_SM89_FP8_PREFILL_TRITON=0 \
  -e NCCL_P2P_DISABLE=0 \
  -e NCCL_IB_DISABLE=1 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  ghcr.io/asougi85/vllm-hy41-sm89:hy41-flash \
  /models/Hy4.1-flash-INT4 \
  --served-model-name Hy4.1-flash-INT4 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_ds_mla \
  --data-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --all2all-backend allgather_reducescatter \
  --max-model-len 524288 \
  --max-num-batched-tokens 2048 \
  --long-prefill-token-threshold 2048 \
  --long-prefill-token-threshold-adaptive \
  --pp-microbatch-min-tokens 2048 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555,"lmcache.mp.mq_timeout":30}}' \
  --speculative-config '{"num_speculative_tokens":7,"method":"dfly"}' \
  --enable-auto-tool-choice \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --reasoning-effort-map '{"none":"no_think","minimal":"no_think","low":"high","medium":"high","high":"high","xhigh":"high"}'
```

---

## 4. 关键环境与容器参数说明

| 参数 | 作用 | 是否建议修改 |
| :--- | :--- | :--- |
| `TORCH_DIST_USE_NCCL2=0` | 规避 PyTorch 新 nccl2 路径在 DP 多卡下将 NCCL 显存泄漏到 `cuda:0` 的问题（镜像默认 `0`） | 保持 `0` |
| `VLLM_SM89_FP8_PREFILL_TRITON=0` | `0` 全程走 Humming/Marlin（省 ~2–2.5 GiB/卡）；`1` 在 `M>=512` 切 Triton W8A8 FP8 核（长文本 TTFT 可快约 10%–25%，Decode 无差别） | 可按需改 `1` 对比实测 |
| `NCCL_P2P_DISABLE=0` | 允许 PCIe P2P 直连；若混合 1x 卡重负载下出现 NCCL 卡死/掉卡，改为 `1` 退回 SHM 急救 | 排障时改 `1` |
| `NCCL_IB_DISABLE=1` | 单机禁用 InfiniBand/RoCE 探测，避免启动卡死 | 单机保持 `1` |
| `--ulimit memlock=-1` | 解除锁页内存限制，LMCache 512 GB L1 异步 DMA 与 NCCL 必备 | 保持 `-1` |
| `--ulimit stack=67108864` | 放大单线程栈上限至 64 MB，防止复杂模板/编译栈溢出 | 建议保留 |

---

## 5. 使用 `vllm bench serve` 压测吞吐

直接通过 `docker exec` 在运行中的容器内执行，无需在宿主机安装额外依赖：

```bash
# 选择当前被测容器：vllm-hy41-pp8 或 vllm-hy41-pp2
CONTAINER=vllm-hy41-pp8

# 确认服务就绪
curl -sf http://127.0.0.1:8000/health && echo "READY"
```

### 5.1 长文本 Prefill 吞吐（32K 输入 → 1 输出）

```bash
# 单请求 32K Prefill（测单用户长文本 TTFT）
docker exec -it $CONTAINER vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Hy4.1-flash-INT4 \
  --tokenizer /models/Hy4.1-flash-INT4 \
  --dataset-name random \
  --input-len 32768 \
  --output-len 1 \
  --num-prompts 4 \
  --max-concurrency 1 \
  --num-warmups 1 \
  --ignore-eos

# 4 并发 32K Prefill（打满整机测极限 Prefill 吞吐）
docker exec -it $CONTAINER vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Hy4.1-flash-INT4 \
  --tokenizer /models/Hy4.1-flash-INT4 \
  --dataset-name random \
  --input-len 32768 \
  --output-len 1 \
  --num-prompts 8 \
  --max-concurrency 4 \
  --num-warmups 1 \
  --ignore-eos
```

### 5.2 单请求 Decode 速度（1 并发，1K 输入 → 512 输出）

```bash
docker exec -it $CONTAINER vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Hy4.1-flash-INT4 \
  --tokenizer /models/Hy4.1-flash-INT4 \
  --dataset-name random \
  --input-len 1024 \
  --output-len 512 \
  --num-prompts 3 \
  --max-concurrency 1 \
  --num-warmups 1 \
  --ignore-eos
```

### 5.3 32 并发总吞吐（32 并发，2K 输入 → 512 输出）

```bash
docker exec -it $CONTAINER vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions \
  --model Hy4.1-flash-INT4 \
  --tokenizer /models/Hy4.1-flash-INT4 \
  --dataset-name random \
  --input-len 2048 \
  --output-len 512 \
  --num-prompts 64 \
  --max-concurrency 32 \
  --num-warmups 2 \
  --ignore-eos
```

### 5.4 功能冒烟测试（推理强度映射 / 思考正文分离 / Responses 工具调用）

```bash
# 1) reasoning_effort=high（检查 reasoning 与 content 分离，正文无 </think:opensource>）
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "reasoning_effort": "high",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "请简明推导 1+2+...+100 的值。"}]
  }' | jq '.choices[0].message'

# 2) reasoning_effort=none（映射为 no_think，直接输出正文，无 reasoning）
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "reasoning_effort": "none",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "用一句话介绍深圳市。"}]
  }' | jq '.choices[0].message'

# 3) /v1/responses FunctionTool 调用
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "input": "帮我查一下深圳今天的天气。",
    "reasoning": {"effort": "high"},
    "max_output_tokens": 256,
    "tools": [{
      "type": "function",
      "name": "get_weather",
      "description": "获取城市天气",
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
      }
    }]
  }' | jq '.output'
```

---

## 6. 结果解读与对比建议

1. **核心指标**：
   - `Mean TTFT (ms)`：首字延迟（Prefill 速度核心指标）；
   - `Mean TPOT (ms)` / `Mean ITL (ms)`：单用户每 token 间隔（`1000 / TPOT` ≈ 单用户体验 tok/s）；
   - `Output token throughput (tok/s)`：整机总生成吞吐；
   - `Total token throughput (tok/s)`：总吞吐（输入 + 输出）。
2. **`random` 数据集与 DFly2.1 接受率**：
   - `--dataset-name random` 生成随机噪声 token，DFly 推测解码接受率会偏低，测出的是**保底吞吐**，用于公平对比 `PP=8` vs `PP=2` 及 `TRITON=0` vs `TRITON=1` 非常准确。
   - 查看真实业务下的 DFly 接受率与 LMCache 命中率，可直接看容器日志：
     ```bash
     docker logs -f $CONTAINER | grep -E "SpecDecoding metrics|External prefix cache"
     ```
     真实中文/代码对话的 `Mean acceptance length` 通常在 `2.5–3.5`，实际 Decode 速度会明显高于 `random` 压测值。
