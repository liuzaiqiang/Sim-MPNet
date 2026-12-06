# Sim-MPNet 操作手册（Synapse）

从项目根目录运行：

```bash
git switch codex1
git pull --ff-only origin codex1
bash sh/install_simmpnet.sh
```
安装后台日志以终端输出为准，必须检查 pip check 和 CUDA import 成功后再启动。
```bash
CONDA_BASE=/home/lzq/lzqEnvs/miniconda3 CONDA_ENV_PREFIX=/home/lzq/lzqEnvs/miniconda3/envs/simmpnet bash sh/install_simmpnet.sh
CUDA_DEVICE=0 BATCH_SIZE=1 MAX_EPOCHS=1 MAX_TRAIN_BATCHES=2 PROFILE=0 bash sh/start_train_synapse.sh
CUDA_DEVICE=0 BATCH_SIZE=20 MAX_EPOCHS=300 SEED=2222 bash sh/start_train_synapse.sh
CUDA_DEVICE=0 BATCH_SIZE=20 bash sh/run_seed_queue.sh synapse 2222 2222 3407
CHECKPOINT=/absolute/path/epoch_210_dice_84.23_hd95_18.45_Aorta90.00_GB70.00_KL85.00_KR85.00_Liver95.00_PC70.00_SP90.00_SM85.00.pth bash sh/start_test_synapse.sh
```
最后路径为命名示例，不是已存在的权重。冒烟模式执行完整12病例 Dice 和末轮全指标，可能较慢。仅在真实验收通过后正式训练。默认保留历史入榜 checkpoint，topn.json 为动态榜单。作者使用 256/224 双尺度，不接受任意修改输入分辨率。旧权重未持久化 phi_k，不能直接严格重载；新权重必须严格加载。训练时每轮观察测试集 Dice 并据此排名不属于无偏验证。当前不提供 ACDC/ISIC/SegPC 的虚假启动器。
