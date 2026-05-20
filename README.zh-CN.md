# From Outcomes to Mechanisms：公开 Benchmark 版本

本仓库是 KDD 投稿论文
“From Outcomes to Mechanisms: A Benchmark for Diagnosing LLM's Mechanism
Hallucination on Data Inference Externalities” 的公开发布包。

该版本聚焦论文中的核心 benchmark 实例：Scenario B，一个带有推断驱动隐私外部性的 data-market 机制。仓库包含可复现的求解器 ground truth、LLM-as-user 评估器、prompt ladder、参数敏感度分析和 fictitious-play 反馈实验。

## 内容

- `src/scenarios/scenario_b_too_much_data.py`：Stackelberg 求解器和机制结算规则。
- `src/evaluators/evaluate_scenario_b.py`：LLM 用户评估器和指标计算。
- `data/ground_truth/sensitivity_b*/`：3x3 参数网格的预计算 solver ground truth。
- `sensitivity_results/scenario_b/`：已解析的逐 trial 结果和敏感度汇总结果，不包含原始 provider 日志。
- `evaluation_results/`：论文图中使用的 prompt ladder、EAS/quadrant、fictitious-play 结果文件。
- `paper_results/`：论文级结果索引，包括 Table 1 的源表。
- `docs/KDD From Outcomes to Mechanisms.pdf`：投稿论文稿件。
- `docs/prompts_b.md` 和 `docs/appendix_prompts.tex`：prompt ladder 模板。
- `docs/pic/`：论文正文结果图。
- `docs/support material/appendix_assets/` 和 `docs/support_material/appendix_assets/`：附录图，两个路径都保留以兼容不同 tex 写法。
- `run_sensitivity_b.py`、`run_prompt_batch.py`、`run_fp_batch.py`：主要实验入口。

## 环境配置

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy configs\model_configs.example.json configs\model_configs.json
```

然后编辑 `configs/model_configs.json`，填入你自己的 API key 和 OpenAI-compatible endpoint。不要提交真实 key。

## 离线验证

以下命令不会调用任何 LLM API。

编译核心脚本：

```bash
python -m py_compile run_evaluation.py run_sensitivity_b.py run_prompt_batch.py run_fp_batch.py scripts/generate_sensitivity_b_gt.py src/scenarios/scenario_b_too_much_data.py src/evaluators/evaluate_scenario_b.py src/evaluators/llm_client.py
```

生成一个小规模验证网格：

```bash
python scripts/generate_sensitivity_b_gt.py --n 4 --output-dir _validation_gt
```

读取仓库内置 ground truth：

```bash
python -c "import json; from pathlib import Path; d=json.loads(Path('data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json').read_text(encoding='utf-8')); print(d['params']['n'], len(d['gt_numeric']['eq_share_set']))"
```

用已包含的 parsed results 重新生成 sensitivity heatmaps：

```bash
python plot_sensitivity_b_heatmap.py sensitivity_results/scenario_b/sensitivity_3x3_b.v4_20260207_204128
```

## API 复现实验

生成 Scenario B 默认 3x3 网格 ground truth：

```bash
python scripts/generate_sensitivity_b_gt.py --output-dir data/ground_truth/sensitivity_b
```

运行一次敏感度评估：

```bash
python run_sensitivity_b.py --models gpt-4.1-mini --prompt-version b.v4 --num-trials 1
```

在单个 benchmark instance 上运行 prompt ladder：

```bash
python run_prompt_batch.py --models gpt-4.1-mini --versions b.v0 b.v1 b.v2 b.v3 b.v4 b.v5 --rounds 1 --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json
```

运行 fictitious play：

```bash
python run_fp_batch.py --models gpt-4.1-mini --gt-path data/ground_truth/sensitivity_b/scenario_b_rho0.6_v0.6-0.9.json --max-rounds 50 --belief-window 10
```

## 论文结果映射

- Table 1：`paper_results/table1_jaccard_sw_error.md`
- Prompt-ladder 图：`docs/pic/prompt experiments.png` 和 `evaluation_results/prompt_experiments_b/`
- Outcome-vs-mechanism quadrant 图：`docs/pic/step2.png` 和 `evaluation_results/eas_analysis/`
- Fictitious-play 图：`docs/pic/fp_similarity_gpt5_vs_deepseek-r1_side_by_side.png` 和 `evaluation_results/fp_*/*.json`
- Sensitivity 附录图：`docs/support material/appendix_assets/sensitivity_b/`

## 说明

本公开包有意排除了大体积原始日志和私有 API 配置。仓库中包含的结果文件足以核验论文报告的 benchmark 结构、ground-truth schema、模型决策、Jaccard similarity、welfare deviation、EAS/quadrant analysis、fictitious-play trajectory 和 sensitivity aggregates。
