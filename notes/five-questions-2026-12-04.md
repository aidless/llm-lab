# 五问：llm-lab（2026-12-04）

题面：`.agent-memory/prompts/five-questions.md`（唯一载体）。本轮**只审不改**：不修改项目源码/数据/配置，不 commit，不 push。
底物：`git -C llm-lab rev-parse HEAD` → `2f3d0cde9ced6f1c6872eaf6fefd51b4b929e44b`（sha12 `2f3d0cde9ced`），`git -C llm-lab log -1 --oneline` → `2f3d0cd ci: pr-checks 去掉假绿（不再用 || true 和 command -v pytest 吞掉失败），编译检查改为阻断；测试由 ci.yml 负责`。
机器层基线：`.agent-memory/five-questions/llm-lab.md`（级别 `auto`，2026-12-05T02:57:08Z，`188 个源文件 / 41989 行`，明确标注「Q1 只有静态信号、Q4/Q5 未做」）。本轮升级为 **full**。

## 外部改动记录（不还原，只登记）

`git -C llm-lab status --porcelain` 首行有 3 条：

- ` M selfevolve/core.py`：`git diff --stat` → `1 file changed, 2 insertions(+), 2 deletions(-)`；diff 为两处变量改名（`t`→`task`、`t`→`tool`），无行为变化。
  现 blob `sha256sum selfevolve/core.py` → `a3006732c9ee5185de672f7cab2ec20dd4142f73f560e731bc4e54020b0dc379`；HEAD blob `git show HEAD:selfevolve/core.py | sha256sum` → `e8bd818232429ed22e25d020009953a23c06b50fffe24f2667235ca4930ad35d`；mtime `stat -c '%y %s'` → `2026-11-14 01:03:43.751515718 -0800 54669`。
- `?? knowledge/.research_cl/`、`?? metrics.json`（`stat -c '%y %s' metrics.json` → `2026-11-01 07:57:10.044156600 -0800 98`）：未跟踪，非本轮产生，未触碰。
- 本轮探针产生的 `.llm-lab-demo/`（`llm-lab demo` 的产物目录）已在收尾时 `rm -rf .llm-lab-demo` 删除，收尾 `git status --porcelain` 回到上述 3 条，与开工一致（命令输出）。

## verifier（本轮实跑，命令原文 + 关键输出原文）

- `python3 scripts/resource-guard.py --check` → **`EXIT=0`**（从工作区根跑，命令输出）。`df -h /home` → `613G 586G 21G 97% /`。
- `cd llm-lab/llm_lab && nice -n 10 timeout 240 python3 -m pytest -q tests -p no:cacheprovider` → `3 failed, 416 passed, 2 skipped, 4 warnings in 13.89s`（命令输出，`PYTEST_EXIT=1`）。
  3 个失败是**环境缺可选依赖**，不是本轮代码回归：`ModuleNotFoundError: No module named 'deepeval'`（`tests/test_verifier.py:224`）、`No module named 'langfuse'`（`tests/test_tracer.py:220`/`:358`）；`python3 -c "import langfuse"` 与 `import deepeval` 两条命令均 `ModuleNotFoundError`（命令输出）。注意 `llm_lab/pyproject.toml:27` 把 `langfuse>=2.0.0` 写在**必装依赖**里，`deepeval>=2.0.0` 同段。
- 规模口径（本轮口径＝`llm_lab/` 包内，排除 `.git`/`__pycache__`）：`find . -name '*.py' -not -path './.git/*' -not -path '*/__pycache__/*' | wc -l` → `176`；同口径 `xargs -0 wc -l | tail -1` → `40869 total`（命令输出）。包内 `wc -l llm_lab/*.py | tail -1` → `5426 total`。
- 快路径基线：`nice -n 10 /usr/bin/time -f 'wall=%e s user=%U sys=%S maxrss=%M KB' python3 -m llm_lab.cli demo` → `wall=3.40 s user=1.94 sys=0.71 maxrss=100872 KB`，`PASS | model: offline-demo-v1 | Audit chain: OK (5 rows)`（命令输出）。
- 启动成本拆分（三条命令，均 `time -f 'wall=%e'`）：`python3 -c "import llm_lab.cli"` → `wall=0.29`；`python3 -c "import llm_lab.verifier"` → `wall=0.80`；`python3 -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"` → `wall=0.45`（命令输出；`tiktoken 0.14.0`）。`python3 -c "pass"` → `wall=0.04`。
- 批处理写放大探针（`/tmp/probe_batch_write.py`，非项目文件，用包内 `DeterministicAdapter` 同接口的即时返回假 adapter 调 `run_eval`，每个 N 用独立 `tempfile.mkdtemp`，用完删除）：`N=50 wall=0.21s`、`N=100 wall=0.20s`、`N=200 wall=0.62s`、`N=400 wall=1.78s`（命令输出）。
- profile：`nice -n 10 python3 -m cProfile -s tottime -m llm_lab.cli demo` → `2168913 function calls ... in 10.398 seconds`，`base64.py:65(b64decode)` 调用 `100256` 次 `1.571 s` 累计，`load.py:159(load_tiktoken_bpe)` `2.235 s` 累计（`cProfile` 输出；profile 本身放大耗时，只用于定位热点，不当加速比）。
- 死符号（AST，排除 `llm_lab/tests`、排除带装饰器的 def，因为 typer/FastAPI 路由靠装饰器注册）：`PROD_UNDECORATED_DEFS=291 ZERO_REF=3`，3 处为 `llm_lab/db.py:362 delete_task`、`llm_lab/models.py:80 PlannerTemplate`、`llm_lab/safety/review.py:217 review_packet_hash`（本轮 `/tmp/dead_scan.py` 输出）。不加这条过滤时 `DEFS=840 ZERO_REF=452`，绝大多数是 pytest 测试函数（按名字收集），不能算死代码——这是机器层 `46/505` 与本轮口径差异的来源。
- 静态硬指标：`grep -rn "\beval(\|\bexec(" llm_lab/*.py` 无命中；`grep -rn "shell=True\|subprocess\." llm_lab/*.py` 无命中；`grep -rn "== None\|!= None" llm_lab/*.py` 无命中（命令输出）。

---

## 1. 把这段代码的性能提升 100 倍（题面 `.agent-memory/prompts/five-questions.md:29`）

**裁决：不采纳（100 倍不可达；实测能找到的真实瓶颈是批量写盘 O(N²)，上限约 2.9 倍，本轮只审不改，实施 0 行）。**

- 基线一（快路径，端到端 CLI）：`wall=3.40 s`（`llm-lab demo`，命令输出）。可解释的三块：解释器启动 `0.04 s` + 包导入 `0.29 s` + `llm_lab.verifier` 导入期一次性加载 `cl100k_base`（`llm_lab/verifier.py:16` 的 `_ENC: Encoding | None = tiktoken.get_encoding("cl100k_base")`，模块级执行）约 `0.45–0.80 s`（两条 time 命令输出）。剩下的约 2 s 是 planner→offline provider→verifier→SQLite 哈希链的真实工作。
- 100 倍的量纲：3.40 s 的 1/100 是 34 ms（由 `wall=3.40 s` 除以题面目标 100 得出），而 `python3` 空启动已 40 ms（`python3 -c "pass"` → `wall=0.04`，命令输出）。**进程级 100 倍在本底物上不可能**，理由是可执行的启动成本下限已经超过目标。
- 基线二（真正的批量路径）：`run_eval` 在 `as_completed` 循环里，每完成一个 task 就把**整个** records 列表重写一遍 —— `llm_lab/evalops.py:1078-1085`：
  ```python
  current_by_id[record.task_id] = record
  ordered = [current_by_id[task.id] for task in tasks if task.id in current_by_id]
  write_jsonl(records_path, (item.to_dict() for item in ordered))
  ```
  而 `write_jsonl` 每次都 `mkstemp` + 全量重写 + `os.replace`（`llm_lab/evalops.py:509-525`）。序列化次数 = N(N+1)/2：N=400 时 80,200 次 `json.dumps` + 400 次整文件替换，总写入量按 N²/2 增长。
- 实测超线性（探针输出）：`N=50→0.21s`、`N=100→0.20s`、`N=200→0.62s`、`N=400→1.78s`。N 翻倍 200→400 耗时 ×2.87（1.78/0.62，由两个测量值相除），已超出线性。**可达收益上限 ≈2.9 倍**（同一条比值，实测值不是估计值），改成「每次 append 一行 + 收尾一次 fsync/排序重写」即可拿回；再往上就是文件系统下限，不是 100 倍。
- 结论：真实可达倍数 **≈2.9×（N=400，批处理路径；由实测 1.78 s / 0.62 s 给出上限）**，剩余瓶颈在「每 task 全量重写 records.jsonl」这一设计（`llm_lab/evalops.py:1078-1085`）与不可压缩的进程启动/分词器加载（`llm_lab/verifier.py:16`）。本轮未实施，实测提升 `0`（`git status --porcelain` 与开工一致）。

## 2. 删掉一半代码，同时保留所有功能（题面 `.agent-memory/prompts/five-questions.md:33`）

**裁决：不采纳（可证安全删除量为 3 个符号，远不到一半；能删的量与「保留所有功能」冲突）。** 证据：

- 规模：包内 `5426 total`（`wc -l llm_lab/*.py`），全仓 Python `40869 total`（`find … | xargs wc -l`）。一半＝约 2,700 行，可证安全删除量只有 3 个未被引用的符号（`llm_lab/db.py:362`、`llm_lab/models.py:80`、`llm_lab/safety/review.py:217`，本轮 AST 扫描输出），即便全删也只占总量的千分之一量级。
- 功能没少的判据：`nice -n 10 timeout 240 python3 -m pytest -q tests` → `3 failed, 416 passed, 2 skipped in 13.89s`（命令输出）；3 个失败已定位为环境缺 `deepeval`/`langfuse`（`ModuleNotFoundError` 命令输出），不随删代码变化。本轮没删任何代码、没改断言（`git status --porcelain` 无新增改动）。
- 为什么「删一半」在这仓不成立：`llm_lab/` 是 16 个模块的**并列产品面**（`cli.py:1143` 行、`evalops.py:1361` 行、`main.py:432` 行、`db.py:452` 行……`wc -l llm_lab/*.py` 输出），每个模块都有对应测试（`llm_lab/tests/` 20 个 test 文件）。再往下删就是删 CLI 子命令或删 provider 适配（OpenAI/Anthropic/Gemini/langfuse/promptfoo 各一条路径），属于「缩功能面」，题面通用约束第 2 条明令作废。
- 唯一真实的瘦身素材（未做，列待办）：`llm_lab/pyproject.toml:27` 把 `langfuse`、`deepeval`、`promptfoo` 等写成必装依赖，而 `llm_lab/verifier.py:9-17` 用 `try/except` 把它们当可选（`except Exception: # pragma: no cover - tiktoken optional at import time`）。依赖声明与实际使用契约不一致：本机不装这两个包时 3 个测试直接红（命令输出）。

## 3. 找出所有潜在的边界条件和逻辑漏洞（题面 `.agent-memory/prompts/five-questions.md:37`）

**裁决：采纳（六类逐类枚举，找到 2 条可复现真漏洞；本轮不修，列待办）。** 「所有」不可证，故给枚举方法与每类判据。

**3.1 批量写入是「每 task 全量重写」，崩溃窗口与并发语义不符（资源上限 / 失败注入）— 真漏洞** — `llm_lab/evalops.py:1078-1085`、`:509-525`
复现：`nice -n 10 timeout 120 python3 /tmp/probe_batch_write.py` → `N=200 wall=0.62s`、`N=400 wall=1.78s`（命令输出），N 翻倍耗时 ×2.87（1.78/0.62）。序列化/写盘次数按 `N(N+1)/2` 增长，N=400 时 80,200 次 `json.dumps` + 400 次 `os.replace`（由 `llm_lab/evalops.py:1078-1085` 的循环结构推出）。
危害两条：①大 task set（`evalops/ceval-201` 是 201 题，README 记录的 concurrency 1/4/8 三跑）随规模二次变慢；②`os.replace` 原子但**每步都重写全量**，任务越多单步窗口越长，`kill -9` 落在窗口里丢掉的是「已重写但未完成的排序视图」而不是已完成记录——语义上仍可 resume，但代价随 N 放大。
修法：循环里 `append` 单条 + 每 K 条 `flush/fsync`，收尾按 `task_rank` 排序重写一次；resume 读取端 `read_records` 已能容忍（`llm_lab/evalops.py:550-568`）。验证：同一探针 N=400 应接近线性；`pytest tests/test_evalops.py -q` 的 `test_resume_skips_existing_records`、`test_retry_failed_resume_replaces_failures_without_duplicate_rows` 必须仍绿。

**3.2 必装依赖与可选使用的契约错位，缺依赖时测试直接红而不是 skip（失败注入 / 权限面）— 真漏洞（工程契约）** — `llm_lab/pyproject.toml:27`、`llm_lab/verifier.py:9-17`、`llm_lab/tests/test_verifier.py:224`、`llm_lab/tests/test_tracer.py:220`
复现：`cd llm-lab/llm_lab && nice -n 10 timeout 240 python3 -m pytest -q tests` → `3 failed, 416 passed, 2 skipped in 13.89s`（命令输出）；单跑 `python3 -m pytest -q tests/test_tracer.py::test_get_lf_returns_instance_when_both_keys_set tests/test_verifier.py::TestDeepEvalVerifier::test_run_metric_handles_deepeval_error` → `E ModuleNotFoundError: No module named 'deepeval'`、`tests/test_tracer.py:225: AssertionError: assert None is not None`（命令输出）。
根因：pyproject 把 `langfuse>=2.0.0`/`deepeval>=2.0.0` 写在 `[project].dependencies`（必装），代码却在 `verifier.py:9-17` 用 `try/except` 降级，测试又用 `patch("deepeval.metrics.FaithfulnessMetric", …)` 直接 import 目标模块（缺包时 patch 本身抛 `ModuleNotFoundError`）。三种姿态互相矛盾：声明要必装、运行时当可选、测试当真必装。
修法：要么把 `langfuse`/`deepeval`/`promptfoo` 移到 `[project.optional-dependencies].tracing`/`.metrics` 并在测试里 `pytest.importorskip`，要么把 `verifier.py` 的 try/except 去掉、缺包直接报错。验证：干净 venv 只装 `[dev]` 时 `pytest -q` 全绿（skip 计入 skipped），装齐 extras 后原本 416 passed 不变。

**3.3 已查、无命中的类（给判据，不是「无需修改」）**
- 输入域：`parse_choice` 是**严格**的（`llm_lab/evalops.py:570-595`：只接受 `[A-D]` 或 `Answer: X` 且 `re.fullmatch`，绝不扫散文里的字母），比同类项目常见的「扫全文找字母」fail-open 更保守；`_split_rendered_question`（`:1109-1124`）有 `test_build_dataset_rejects_option_mismatch` 兜底（`llm_lab/tests/test_evalops.py:105`）。
- 并发：`ThreadPoolExecutor(max_workers=config.concurrency)` 单点在 `llm_lab/evalops.py:1072`，`config.concurrency` 在 `EvalConfig.__post_init__` 卡 `1..64`（`:165-166`），CLI 同约束 `typer.Option(1, "--concurrency", "-c", min=1, max=64)`（`llm_lab/cli.py:604`）；`test_concurrency_is_bounded_and_actually_parallel`（`llm_lab/tests/test_evalops.py:284`）与 `test_deterministic_runs_have_same_answer_hash_at_different_concurrency`（`:160`）覆盖。
- 失败注入：三类故障显式归类 `AdapterTimeoutError/AdapterTransportError/AdapterModelError`（`llm_lab/evalops.py:67-77`），`run_one` 只在 `_RETRYABLE` 上重试（`:648-670`）；负 backoff 在 `EvalConfig.__post_init__:168-169` 就拒（`raise EvalOpsError("backoff_seconds must be non-negative")`），CLI `--backoff-seconds` 有 `min=0.0`（`llm_lab/cli.py:607`）—— 与 gsm8k 项目那条负 backoff 崩溃不同，这里是**已挡住**的。
- 资源上限：`max_retries` 限 `0..10`（`:167-168`），`max_tokens>=1`（`:170`），`timeout_seconds>0`（`:166-167`）。
- 时序：`max_retries` 重试用指数退避 `config.backoff_seconds * (2 ** (attempt - 1))`（`llm_lab/evalops.py:654-655`），上界由 `max_retries<=10` 与 backoff 输入决定；无「无限等待」路径（无 `while True`，`grep -n "while True" llm_lab/*.py` 无命中）。
- 权限 / 代码执行：包内**无** `eval`/`exec`/`shell=True`/`subprocess`（三条 grep 无命中，命令输出）；模板名与导出路径有 `test_save_custom_template_rejects_path_traversal`、`test_delete_template_rejects_path_traversal`（`llm_lab/tests/test_planner.py:168,179`、`llm_lab/tests/test_api.py:171,182`）覆盖。
- 做不到：完整安全面（`llm_lab/main.py` FastAPI 路由的认证覆盖）本轮只抽了 `test_auth.py` 的 9 个用例，未逐路由人工核对；`llm_lab/db.py:255` 有一处 `except Exception:`（`grep -n "except Exception:" llm_lab/db.py` 输出 `255`）上下文需人读，未判定为漏洞。

## 4. 假设你有无限时间，重新审视整个技术方案（题面 `.agent-memory/prompts/five-questions.md:41`）

**裁决：部分采纳（1 条真该改：批处理的持久化模型；1 条判定为「只是更优雅」，不采纳）。**

- **当前方案最贵的决定**：把「崩溃安全」实现成「每完成一题就全量重写整个结果文件」，而不是「追加 + 收尾整理」。代价就是第 1 条量到的 N² 写放大（`llm_lab/evalops.py:1078-1085`，N=400 时 80,200 次序列化）与第 3.1 条的长窗口。这个决定之所以贵，是因为它把「可恢复性」的正确性绑在了每次写盘的原子性上，而 resume 的校验（`config_hash`/`task_set_hash`/`task_count`，`llm_lab/evalops.py:1005-1040`）本来就足以独立保证正确性——写盘频率其实不影响安全，只影响速度。
- **如果今天重做**：`records.jsonl` 只追加（append-only，一行一记录，写失败就截断到最后一整行），`run-meta.json` 冻结 config/task hash（现在已有），收尾一次性排序生成 `report.json`。这样崩溃安全由「单行 append 的原子性 + 截断修复」保证，resume 逻辑不变，N² 消失。`write_jsonl`（`:509-525`）保留给 report 输出，语义正好匹配「一次写全量」。
- **迁移成本与回滚点**：影响面是 `llm_lab/evalops.py` 的 `run_eval`（`:980-1105`）与 `read_records`（`:550-568`）+ 3 个 resume 测试（`llm_lab/tests/test_evalops.py:181,206,246`）；工作树除外部改动外干净（`git status --porcelain` 3 条，与开工一致），回滚＝`git revert` 单个 commit，HEAD `2f3d0cde9ced6f1c6872eaf6fefd51b4b929e44b`。人力与墙钟**未测量**，不写估算。
- **真该改 vs 只是更优雅**：真该改 = 上一条 + 3.2 的依赖契约。只是更优雅而**不采纳** = 把 `cli.py`（1143 行）按子命令拆成多文件、把 16 个模块合并成少数几个 facade：前者会打散 `typer` 的注册顺序与 `test_cli.py` 的 42 个用例，后者会破坏 README 里逐命令的可用面（`README.md` 的 "What you can inspect" 表），收益只有行数好看。
- **与第 1/2 条交叉**：3.1 的 append 只改变批处理常数项，不会让第 2 条的「删一半」变成可能（可证安全删除仍是 3 个符号）；第 1 条的 2.9× 上限也不因方案改动而被突破，因为启动 + 分词器加载是另一条独立下限。第 1 条的 `0` 提升与本条未实施一致：本轮没有任何代码变更。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍（题面 `.agent-memory/prompts/five-questions.md:45`）

**裁决：采纳（4 项有判据的差距；本轮只审不改，改动列待办）。**

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `llm_lab/pyproject.toml:27` 必装 `langfuse>=2.0.0`，`deepeval>=2.0.0` 同段；代码 `llm_lab/verifier.py:9-17` 当可选；本机 `import langfuse`/`import deepeval` 均 `ModuleNotFoundError`，`pytest -q tests` → `3 failed, 416 passed`（命令输出） | 依赖声明、运行时降级、测试姿态三者矛盾；干净环境跑测试必红 3 条 | 拆 `[project.optional-dependencies]` 的 `tracing`/`metrics` extras；相关测试 `pytest.importorskip` 或 `pytest.mark.skipif`；CI 的 `.[dev]` 显式加 extras 保持覆盖 | 只装 `[dev]` 的干净 venv `pytest -q` 全绿（3 条计入 skipped）；装齐 extras 后仍 416 passed |
| 5.2 | `llm_lab/evalops.py:1078-1085` 每 task 全量重写；探针 `N=200→0.62s`、`N=400→1.78s`（命令输出） | 批处理 I/O 随 N² 增长，且 resume 测试已能独立保证正确性，重写频率是纯浪费 | append-only + 收尾排序重写一次（见第 4 条） | 同探针 N=400 接近线性；`pytest tests/test_evalops.py -q` 3 个 resume 用例仍绿 |
| 5.3 | `llm_lab/verifier.py:16` 模块级 `tiktoken.get_encoding("cl100k_base")`；`import llm_lab.verifier` → `wall=0.80`，裸 `tiktoken.get_encoding` → `wall=0.45`（命令输出）；demo 里 `load_tiktoken_bpe` 累计 `2.235 s`（cProfile） | 只用结构校验/关键词校验的路径也付分词器加载成本 | 改成 `functools.lru_cache` 包一层「首次用时才加载」；`count_tokens` 走缓存 | `llm-lab demo --verifier structural` 的 wall 应下降；`tests/test_verifier.py` 的 token 计数用例（`:383 test_uses_tokenizer_not_word_count`）仍绿 |
| 5.4 | `llm_lab/db.py:362 delete_task`、`llm_lab/models.py:80 PlannerTemplate`、`llm_lab/safety/review.py:217 review_packet_hash` 在包内无引用（AST 输出 `ZERO_REF=3`） | 3 个未用符号（可能是预留 API，需人确认后再删） | 先确认非公开 API，再删或补测试锚定 | 删除后 `pytest -q tests` 仍 416 passed |

不属于本轮：`pytest` 的 `--timeout` 配置项在 `llm_lab/pyproject.toml` 里启用但本机未装 `pytest-timeout`，首跑报 `unrecognized arguments: --timeout=30`（命令输出），去掉该参数才跑起来；这是本地 venv 缺 dev extras，不是项目缺陷，留待 CI 侧（CI 装 `.[dev]` 会带上）。

---

## 待办 / 未做

- **未做（本轮只审不改）**：3.1 append-only 改造、3.2 依赖 extras 拆分、5.3 分词器懒加载、5.4 三个死符号确认；第 1 条 2.9× 收益未实施。建议顺序：先 5.1/3.2（干净环境红 3 条最先咬人），再 5.2/3.1（同一处改动，收益可测），最后 5.3、5.4。
- **做不到**：100 倍性能目标 —— 进程启动已 40 ms，是 3.40 s 目标的 1/100 的 1.2 倍（由两条实测墙钟相除），量纲上不可达；可测上限 2.9× 来自批处理写放大，不是 100×。
- **未做**：3 个失败的测试未修（属环境缺包，只记为证据）；FastAPI 全路由认证覆盖未逐条人工核对；`llm_lab/db.py:255` 的 `except Exception:` 未判定。
- **没做**：不改源码/数据/配置、不 commit、不 push（`git status --porcelain` 与开工一致；AGENTS.md 第 3 条）；探针目录 `/tmp/probe-batch-*` 与 `/tmp/probe_batch_write.py`、`/tmp/dead_scan.py` 均为临时文件，未落进项目；`llm-lab demo` 产生的 `.llm-lab-demo/` 已删除。
- **一句话总结**：先删掉「每完成一题就全量重写 records.jsonl」这一步（`llm_lab/evalops.py:1078-1085`），它是本项目唯一实测到的超线性成本（N=400 时 ×2.87，实测 0.62 s→1.78 s），改动小、可测、不影响任何正确性判据。
