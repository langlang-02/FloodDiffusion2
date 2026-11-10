# 仓库贡献指南

## 项目结构与模块组织

FloodDiffusion 2 基于 PyTorch 和 Lightning 实现流式动作生成。`models/` 包含扩散模型、VAE、注意力和损失实现；`datasets/` 提供动作数据加载器；`metrics/` 负责评估；`visualization/` 负责动作恢复与渲染。根目录脚本提供训练、生成、评估和预处理入口。实验配置位于 `configs/`，FK 工具和官方 SEED 评估适配器位于 `tools/`，回归测试位于 `tests/`，项目网站及其资源位于 `docs/`。

## 环境、训练与开发命令

使用 Python 3.10 及以上版本；训练与推理建议使用 Linux 和 NVIDIA GPU。以下命令均在仓库根目录执行：

- `python setup_project.py`：安装依赖，下载发布的模型权重及共享资源。
- `python setup_project.py --with-data`：额外下载已处理的数据集。
- `python setup_project.py --check`：检查本地资源，不下载文件。
- `python train_df.py --config configs/df_humanml3d_263.yaml`：训练 HumanML3D 模型。
- `python evaluate.py --config configs/df_humanml3d_263.yaml`：评估配置指定的权重。
- `python -m unittest discover -s tests -v`：执行回归测试。

训练其他发布版本时，替换为对应的 SEED 或路径条件 YAML。已测试的依赖版本记录在 `requirements-tested.txt`。

## 代码风格与命名约定

Python 使用四空格缩进，函数和变量采用 `snake_case`，类采用 `PascalCase`。按现有代码风格组织导入，为不直观的行为补充简短文档字符串。保留模块路径和配置目标中的 `HumanML3D263`、`MEI138` 等表征名称。当前没有统一的格式化或静态检查配置。

## 测试要求

使用标准库 `unittest`，配合 mock 和临时目录。测试文件命名为 `test_*.py`，方法命名为 `test_<行为>`。为行为变更添加针对性检查，优先使用 CPU 小样本，避免测试时下载完整模型。FK 参考回归检查需要设置 `FLOOD_FK_REFERENCE_DIR`，当前没有覆盖率门槛。注意：`tests/` 被 Git 忽略，提交新增测试时需显式纳入版本管理。

## 提交与合并请求

此前 Git 所有权检查阻止了历史读取，因此这里不声明已有提交格式约定。提交主题应简短，使用动作描述并指出受影响模块。合并请求应说明行为变化、受影响配置、关联问题，以及验证命令和结果；涉及生成或可视化效果时，附上示例动作渲染。

## 配置与资源管理

机器专用路径写入被忽略的 `configs/paths.yaml`。不要提交下载的数据、权重和运行输出。通过环境变量提供 W&B 凭据。遵守第三方资源许可，尤其是需单独获取的 SMPL-H 人体模型。

## G1 rot69 latent 训练

`g1_fd2/` 提供冻结的 G1 VAE、CLIP 分段文本和数据适配器，`train_g1_fd2.py` 为 FD2 Partial Attention 训练入口。具体配置和恢复方法见 `README_G1_FD2.md`。以 `langlang` 用户在 Zellij 中执行 `bash scripts/run_g1_fd2_segment_3gpu.sh`，默认使用物理 GPU1/2/3、每卡64、共享历史8窗口。使用该用户已有的在线 W&B 凭据，不读取或替换为 root 账户凭据。不要修改运行中实验身份记录所包含的源码。
