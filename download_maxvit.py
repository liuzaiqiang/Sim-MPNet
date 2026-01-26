import timm

# 224 输入版本
model_224 = timm.create_model(
    "maxvit_tiny_rw_224",
    pretrained=True
)

# 256 输入 + rmlp 版本（你项目里也在用）
model_256 = timm.create_model(
    "maxvit_rmlp_tiny_rw_256",
    pretrained=True
)

print("Done.")
