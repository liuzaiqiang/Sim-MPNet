import timm
"""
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

"""
import timm
import os

m1 = timm.create_model("maxvit_rmlp_small_rw_224", pretrained=True)
m2 = timm.create_model("maxxvit_rmlp_small_rw_256", pretrained=True)

print("Loaded OK.")
print("HF cache:", os.path.expanduser(r"~\.cache\huggingface\hub"))
print("Torch cache:", os.path.expanduser(r"~\.cache\torch\hub\checkpoints"))