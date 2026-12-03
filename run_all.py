"""B04 三章合并完整程序 —— 单一入口。

信号分选（Chapter 1）→ 型号识别（Chapter 2）→ 工作模式识别（Chapter 3）

示例：
    python run_all.py --a "初赛数据_A榜_A类传感器训练数据.csv" ^
                      --b "初赛数据_A榜_B类传感器训练数据.csv" ^
                      --output "output/full_run"

产物：
    output/full_run/pulse_predictions.csv   七列提交表（型号、状态均已填写）
    output/full_run/object_track_links.csv  A/B 航迹关联表
    output/full_run/summary.json            运行摘要
    output/full_run/_stages/                三章各自的中间结果与日志
"""

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(
        description="B04 信号分选 + 型号识别 + 工作模式识别 合并程序",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="A 类传感器原始 PDW CSV")
    parser.add_argument("--b", required=True, help="B 类传感器航迹 CSV")
    parser.add_argument("--output", required=True, help="最终结果目录（新建或空目录）")
    parser.add_argument("--work", default=None,
                        help="三章中间结果目录，默认 <output>/_stages")
    parser.add_argument("--torch-python", default=None,
                        help="可导入 torch 的 python.exe（默认自动探测）")
    parser.add_argument("--sorting-csv", default=None,
                        help="复用已有分选结果 pulse_predictions.csv，跳过第一章")
    parser.add_argument("--resume", action="store_true",
                        help="复用 --output/_stages 下已完成的章节结果")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--version", action="version", version="B04 merged pipeline 1.0.0")
    args = parser.parse_args()

    from b04merge.orchestrator import run

    summary = run(args.a, args.b, args.output, work_dir=args.work,
                  torch_python=args.torch_python, sorting_csv=args.sorting_csv,
                  resume=args.resume, device=args.device, batch_size=args.batch_size)
    print("\n提交文件:", summary["final"]["csv"])
    print("对象型号:", summary["final"]["classes"])


if __name__ == "__main__":
    main()
