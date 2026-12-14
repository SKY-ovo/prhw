from remotezip import RemoteZip
import os

hf_endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
url = f"{hf_endpoint}/datasets/HaisuGuan/EVOBC/resolve/main/Data-CN.zip"

with RemoteZip(url) as zf:
    names = zf.namelist()
    # 1. 先打印前 30 条路径，确认实际的文件夹/文件名规则
    print("示例路径:", names[:30])

    # 2. 根据实际路径规则筛选甲骨文（请根据第 1 步输出调整关键词）
    obc_files = [
        n for n in names
        if not n.endswith("/") and ("OBC" in n or "Oracle" in n)
    ]
    print(f"匹配到甲骨文文件数: {len(obc_files)}")

    # 3. 确认匹配数正确后，再取消下面注释运行解压
    os.makedirs("./downloads/evobc_obc", exist_ok=True)
    for name in obc_files:
        zf.extract(name, path="./downloads/evobc_obc")