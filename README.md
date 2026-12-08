# 文献引用完整性复现代码

[指导教师个人主页](https://faculty.sdu.edu.cn/yinjianhua/zh_CN/index.htm)

此项目复现生物医学论文中的证据句检索和引用支持关系判定。主要入口位于 `CitationAccuracyClassificationCode/`，包括 BM25 与 MonoT5 检索、MultiVerS 训练和检索重排、弃权分析与断言分解实验脚本。

## 数据与快速检查

从原项目固定版本下载标注到 `Data/annotations.zip`，随后运行数据完整性检查与无模型权重的 BM25 冒烟测试。

```bash
mkdir -p Data
curl -fL -o Data/annotations.zip https://raw.githubusercontent.com/ScienceNLP-Lab/Citation-Integrity/e9823957bb263db9ae402351b76d88ff1a723712/Data/annotations.zip
cd CitationAccuracyClassificationCode
python ci_data.py ../Data/annotations.zip
python ci_retrieve.py --annotations ../Data/annotations.zip --out ../runs/bm25-smoke --no-reranker --ks 20 --limit 3
```

## 完整检索与训练

课程实验环境使用 Python 3.12.3、PyTorch 2.9.1（CUDA 12.8）、Transformers 5.19.0 和单卡 RTX A6000。现代训练入口还需要 NumPy。目录内的 `requirements.txt` 记录上游旧版实现依赖，供 `train_target.py` 与 `multivers/` 参考。

- 运行 `python ci_retrieve.py --annotations ../Data/annotations.zip --out ../runs/retrieval --ks 5 10 20` 生成完整检索结果。检索默认从 Hugging Face 获取 MonoT5 权重。
- 运行 `python get_checkpoint.py healthver` 和 `python get_checkpoint.py longformer_large_science` 下载训练初始化权重。下载脚本依赖 `wget`。
- 从检索输出的各划分 JSONL 读取 `instance_id` 和对应的 `selected["20"]`，合并为 `{"instance_id": [句子下标, ...]}` 结构的 JSON。将文件作为 `ci_train.py` 的 `--retrieval` 输入，设置 `--retrieval-mode topk`，并提供 `--annotations` 和 `--out-dir`。

原项目为 ScienceNLP-Lab/Citation-Integrity，使用版本 `e9823957`。`LICENSE` 与 `LICENSE-MULTIVERS` 保留了上游许可声明。原论文 DOI 为 `10.1093/bioinformatics/btae420`。[原项目与数据来源](https://github.com/ScienceNLP-Lab/Citation-Integrity/tree/e9823957bb263db9ae402351b76d88ff1a723712)
