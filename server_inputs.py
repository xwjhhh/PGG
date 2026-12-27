"""仅在服务器本机整理论文所需输入。校验原始文件，复制到独立目录。不会启动仿真或训练。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
META = ROOT/"reproduction"
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def materialize(src, dest, local_archive=False):
    """如果原文件有变化，停止并指出路径，已写入的输入可在下次校验后复用。"""
    index = json.loads((META/"audit/server_files.json").read_text(encoding="utf8"))
    records = []
    for key, info in index.items():
        source_path = Path(key) if local_archive else Path(info["path"])
        src_file = src / source_path
        bundled = META / key
        if bundled.is_file():
            records.append((key, bundled, info.get("bundle_sha256", info["sha256"])))
        else:
            records.append((key, src_file, info["sha256"]))
    for key in ("prepare.py","rebuild/shared_stages.json","run_paper.py","audit/server_files.json"):
        f = META/key
        records.append((key, f, sha(f)))
    if dest is not None:
        dest = dest.resolve()
        if dest in (ROOT, src.resolve()) or dest.is_relative_to(META):
            raise ValueError(dest)
        if dest.exists() and any(dest.iterdir()) and not (dest/".paper-inputs").is_file():
            raise ValueError(f"请选择新的输入目录，保留已有文件 {dest}")
        dest.mkdir(exist_ok=True, parents=True)
        (dest/".paper-inputs").touch()
    for key, f, expected in records:
        if dest is None:
            if not f.is_file() or sha(f)!=expected:
                raise ValueError(f"源文件缺失或有变化 {f}")
            continue
        to = dest/key
        if not to.resolve().is_relative_to(dest) or to.is_symlink():
            raise ValueError(key)
        if not to.exists():
            if not f.is_file():
                raise FileNotFoundError(f)
            to.parent.mkdir(exist_ok=True,parents=True)
            tmp = to.with_suffix(to.suffix + ".copying")
            shutil.copyfile(f,tmp)
            if sha(tmp)!=expected:
                raise ValueError(f"服务器文件与论文归档不同 {f}")
            tmp.replace(to)
        elif sha(to)!=expected:
            raise ValueError(f"已有输入与清单不同 {to}")
    print(f"已校验 {len(index)} 份项目文件和 4 份辅助文件。{dest or '仅检查'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True,help="local archive root, or original xwj_test workspace root")
    ap.add_argument("--dest",type=Path,default=ROOT/"inputs")
    ap.add_argument("--check",action="store_true",help="只读核验来源文件")
    ap.add_argument("--local-archive",action="store_true",help="--source 指向本地 PGG_CL87_CL114 归档")
    a=ap.parse_args()
    materialize(a.source, None if a.check else a.dest, a.local_archive)
