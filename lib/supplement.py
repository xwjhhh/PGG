"""补表。按来源验证预测符号、对比固定名单与人工替换、汇总未见动作。
单个训练种子内先算比率，跨种子再算均值和样本标准差，控制步不充当独立训练重复。
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import report as rp


def priority(args, out):
    """优先四项只显示 CL38/seed0。空值与真实零分分开，归档评测单列。"""
    rows = []
    results = args.results
    reports = results / "reports"
    pilot = results / "order38/seed0"

    def add(name, source, metric, value, unit, note, ready):
        status = ("已统计" if value is not None else "不可计算") if ready else "待运行"
        rows.append({"项目":name, "数据来源":source, "指标":metric,
                     "数值":round(value, 5) if isinstance(value,float) else value,
                     "单位":unit, "状态":status, "说明":note})

    file = pilot / "fixed456.json"
    fixed = rp.read(file) if file.is_file() else None
    if fixed:
        rp.verify_run(fixed,38,0,"fixed456",file)
        rp.validate(fixed,rp.manifest(args.archive,38),str(file))
    for key, label in [("success_rate","严格通过率"),("completion","完成度"),("correction_share","修正调用率")]:
        add("01 固定名单","order38/seed0/fixed456.json",label,100*fixed[key] if fixed else None,
            "%","只保留 T4、T5、T6 各自的修正。",bool(fixed))

    path = reports / "confusion/summary.json"
    d = rp.read(path) if path.is_file() else None
    add("02 路由","confusion/summary.json","逐步命中率",d["steps"]["accuracy_pct"] if d else None,
        "%","归档 g0、g1 路由相同，只统计一次。",bool(d))
    add("02 路由","confusion/summary.json","逐段众数命中",d["clips"]["correct"] if d else None,
        "段 / 40","逐段最高频候选命中，不能替代正确编号干预。",bool(d))

    path = reports / "oracle/summary.csv"
    pair = None
    if path.is_file():
        with path.open(encoding="utf-8-sig",newline="") as f:
            pair = next((r for r in csv.DictReader(f) if (r["order"],r["seed"],r["scope"])==("38","0","all")),None)
    for key, label in [("strict_worse","严格通过副本数减少"),("completion_worse","平均完成度下降")]:
        add("03 真实编号","oracle/summary.csv",label,int(pair[key]) if pair else None,
            "段 / 40","对照只用主干，每段 4 副本。T7 两组均用主干。",bool(pair))

    path = pilot / "gain_accuracy.json"
    paired = rp.read(path)["paired"] if path.is_file() else None
    for key, label, unit in [("n","有效样本数","区块"),("sign_accuracy_pct","收益符号准确率","%"),
                             ("balanced_accuracy_pct","平衡准确率","%"),("majority_rate_pct","多数类基线","%")]:
        add("04 收益预测","order38/seed0/gain_accuracy.json",label,paired[key] if paired else None,
            unit,"起点未失败且可对齐下一次记账。正收益为正类。",bool(paired))

    history = defaultdict(list)
    for method, rep, doc in rp.archived(args.archive):
        history[method].append(100*doc["success_rate"])
    for method, title in [("never","只用主干"),("always","逐步调用"),("stay","PGG 累积收益"),
                          ("hindsight","人工名单，T5 改用 T6")]:
        add("归档对照",method,"严格通过率",rp.mean(history[method]),"%",
            title+"。CL38 训练种子 0 的两份同权重评测均值。",True)
    rp.table(out/"overview.csv",rows)
    print("CL38 训练种子 0 前四项速查表",out/"overview.csv")


def write_stats(out, values, common=None):
    per_order, total = rp.summaries(values)
    if common:
        for (method, metric), v in sorted(common.items()):
            per_order.append(dict(method=method, metric=metric, order="shared", **rp.stats(list(v.values()))))
    rp.table(out / "by_order.csv", per_order)
    rp.table(out / "overall.csv", total)


def gain(args, out):
    records, values = [], defaultdict(dict)
    for order, seed, method, row in rp.experiments(args):
        if method != "gain_accuracy" or seed not in args.seeds:
            continue
        p = row["paired"]
        src = args.results / f"order{order}/seed{seed}" / p["paired_csv"]
        rp.check(src.is_file() and p["horizon"] == 32 and p["mode"] == method, str(src))
        labels = dict(rp.manifest(args.archive, order).values())
        sets = {"all": p, "sensitivity": p["sensitivity"], "all_starts": p["all_starts"], **p["by_origin"]}
        for label, data in sets.items():
            rp.check(data["n"] == sum(data[k] for k in ("tp","tn","fp","fn")), str(src))
            source = labels.get(label, label)
            fields = {k:data[k] for k in ("n","positive","negative","tp","tn","fp","fn","sign_accuracy_pct",
                     "balanced_accuracy_pct","majority_rate_pct","held_agreement_pct","mae","mean_decision_regret")}
            records.append(dict(order=order,seed=seed,scope=label,source=source,**fields,
                                first_block_aa_max=p["audit"]["first_block_aa_max_abs"],
                                sensitivity_threshold=p["sensitivity_abs_gain_gt"]))
            for k, v in fields.items():
                if v is not None:
                    values[source,k][order,seed] = v
    rp.check(records, "没有收益配对记录，先执行 04")
    rp.table(out/"prediction.csv", records)
    write_stats(out, values)
    print(f"已按真实语义类别汇总 {len(records)//9} 套权重的预测收益。")


def extra(args, out):
    """动机与主表配对比较。既报告平均差异，也报告每一方向有多少组。"""
    cells, stats = defaultdict(dict), defaultdict(dict)
    for order, seed, method, d in rp.experiments(args):
        if seed in args.seeds:
            cells[order,seed][method] = d
    comparisons = [("always", "never"), ("stay", "never"), ("stay", "always"),
                   ("fixed456", "always"), ("hindsight", "fixed456"), ("stay", "fixed456"),
                   ("task_id", "never"), ("task_id", "always"), ("true_gate", "stay"),
                   ("stay", "dwell"), ("stay", "reference"), ("stay", "single"),
                   ("stay", "h8"), ("stay", "h16"), ("stay", "no_xi")]
    detail, directions, xi = [], [], []
    for a,b in comparisons:
        tag = f"{a}_minus_{b}"
        for (order, seed), cell in sorted(cells.items()):
            if a not in cell or b not in cell:
                continue
            lhs, rhs = cell[a], cell[b]
            rp.compare(lhs,rhs,tag)
            row = {k+"_pp":100*(lhs[k]-rhs[k]) for k in ("success_rate","completion","correction_share")}
            detail.append(dict(order=order,seed=seed,pair=tag,**row))
            for k,v in row.items():
                stats[tag,k][order,seed] = v
            if b == "no_xi":
                scale = rhs["normalized_xi_max_abs"]
                xi.append(dict(order=order,seed=seed,normalized_xi_max_abs=scale,identical_input=scale==0))
        values = stats.get((tag,"success_rate_pp"),{})
        if values:
            directions.append(dict(pair=tag,cells=len(values),positive=sum(x>0 for x in values.values()),
                                   zero=sum(x==0 for x in values.values()),negative=sum(x<0 for x in values.values())))
    rp.check(detail, "没有可以配对的结果")
    rp.table(out/"differences.csv",detail)
    rp.table(out/"directions.csv",directions)
    rp.table(out/"xi_check.csv",xi)
    write_stats(out,stats)


def heldout(args, out):
    stats, shared = defaultdict(dict), defaultdict(dict)
    detail = []
    for seed in args.seeds:
        for order in (*rp.ORDERS, None):
            folder = Path(f"order{order}" if order else "joint") / f"seed{seed}"
            anchor = None
            for method in (["never","always","stay"] if order else ["joint"]):
                name = folder / (method+".json")
                d = rp.read(args.results / "heldout" / name)
                known = rp.read(args.results / name) if (args.results / name).exists() else None
                rp.verify_run(d,order,seed,method,name)
                rp.check(d["total"] == len(d["per_clip"]) == 2500 and d["reps"]==1,str(name))
                if known:
                    rp.check(known["weights_sha256"]==d["weights_sha256"],str(name))
                identity = d["weights_sha256"], d["test_index_sha256"], set(d["per_clip"])
                if anchor is not None:
                    rp.check(anchor==identity, f"未见动作的跨方法权重或清单不同 {name}")
                anchor = identity
                for cat, r in {"all":d, **d["categories"]}.items():
                    row = {k+"_pct":100*r[k] for k in ("success_rate","official_rate","completion")}
                    detail.append(dict(order=order or "shared",seed=seed,method=method,category=cat,
                                       passes=r["strict_pass"],n=r["total"],**row))
                    for k, v in row.items():
                        if order:
                            stats[method,cat+"_"+k][order,seed] = v
                        else:
                            shared[method,cat+"_"+k][seed] = v
    rp.table(out/"records.csv",detail)
    write_stats(out,stats,shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    actions = {f.__name__:f for f in (gain, extra, heldout, priority)}
    parser.add_argument("--action",choices=actions,required=True)
    parser.add_argument("--seeds",default="0,1,2")
    args = parser.parse_args()
    args.seeds = [int(x) for x in args.seeds.split(",")]
    out = args.results / "reports" / args.action
    assert not out.resolve().is_relative_to(args.archive.resolve())
    out.mkdir(parents=True,exist_ok=True)
    actions[args.action](args,out)
