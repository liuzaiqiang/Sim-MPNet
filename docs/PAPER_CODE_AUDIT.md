# Sim-MPNet 初步审计（2026-12-07）

原始版本 2b3377b0cdf2e05bf8e8eb5f0d36b13cf3f02e2e；EMCAD 只读参考 95073da7dd511e2e1f874fa105f4c0e5ea741447。
正式论文：https://openaccess.thecvf.com/content/ICCV2025/papers/Tang_Similarity_Memory_Prior_is_All_You_Need_for_Medical_Image_ICCV_2025_paper.pdf
官方仓库：https://github.com/vpsg-research/Sim-MPNet

- 原代码 DMW-LA eval 时仍执行 warmup、prototype pool 更新和 EMA，导致测试污染训练状态。现以 self.training 门控。
- phi_k 原为普通 list，不进入 state_dict；改 ModuleList，旧权重缺失相应键，不能宣称严格重载兼容。
- warmup 边界原为 <=，在 2000 次采样并聚类后还会额外采样一次；改为 <。这是影响训练轨迹的明确修复，不是论文新增模块。
- 原作者训练 AdamW、固定 lr=1e-4、weight_decay=1e-4、四头15种组合、CE/Dice 0.3/0.7 保留。W-LD 从零基 epoch>100 开始保留。
- DSGIM 循环内 i 每次重新设为1，可能与论文衰减机制不一致；保留作者行为，待正式复核。
- 测试 12 cases 每轮观察并用于 Top-N，属于测试集模型选择，不能报告为独立无偏估计。正式论文应预先指定 checkpoint 或另设独立外部测试。
- 作者空类 Dice/HD95 规则保留；假阳性且 GT 为空时 Dice=1, HD95=0，属于非标准约定，不擅自改写。
- 作者 HD95 未传 voxelspacing，不声称为 mm。
- 原 README 报告 Synapse/ACDC/SegPC/ISIC2018，但当前代码只有 Synapse 入口。其余尚未适配，不声称支持。
- 当前没有服务器 GPU、真实数据、预训练文件，全部真实训练测试 NOT RUN。此提交属于初步修复，不是科研验收完成。
