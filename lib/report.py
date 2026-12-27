"""论文分析工具。仅读取 CL38 格式的评测 JSON，写入 results/reports/。
confusion 解释逐步误路由，categories 报告七类动作，oracle 分离误选与误用，
summary 按训练种子汇总，protocol 核对等预算联合训练与 PS01 的比较口径。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ORDERS = (38, 48, 53, 63, 101)
TASKS = tuple(f"T{i}" for i in range(1, 8))
LABELS = {"walk": "走", "run": "跑", "sprint": "冲刺", "jump": "跳",
          "dance": "舞蹈", "fight": "格斗", "fall": "起身"}
ROUTES = {"always": (1,2,3,4,5,6,0), "never": (0,)*7,
          "hindsight": (0,0,0,4,6,6,0), "fixed456": (0,0,0,4,5,6,0)}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def table(path, rows, header=None):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        if rows or header:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else header)
            writer.writeheader()
            writer.writerows(rows)


def manifest(archive, order):
    f = archive / f"runs/cl{order}/manifest.csv"
    with f.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    clips = {r["clip"]: (r["task"], r["category"]) for r in rows}
    check(len(clips) == len(rows) == 40, f"{f} 动作数异常")
    check(len(set(clips.values())) == 7 and set(dict(clips.values())) == set(TASKS)
          and set(dict(clips.values()).values()) == set(LABELS), str(f))
    return clips


def archived(archive):
    for method, folder, stem in [
        ("always", "cl76", "rolling_all"), ("never", "cl76", "rolling_off"),
        ("hindsight", "cl76", "rolling_base"), ("stay", "cl87", "utility_all_stay"),
        ("return", "cl87", "utility_all_return"),
    ]:
        for rep in range(1 if method == "return" else 2):
            yield method, f"g{rep}", read(archive / f"runs/{folder}/g{rep}/{stem}.json")


def validate(doc, clips, tag):
    check(set(doc["per_clip"]) == set(clips) and doc["clips"] == len(clips), f"{tag} 动作列表不符")
    check(doc["reps"] == 4 and doc["total"] == 160, f"{tag} 副本数量不符")
    for key in ("weights_sha256", "scorer_sha256", "upstream_sha256"):
        check(bool(doc.get(key)), f"{tag} 缺少 {key}")
    rows = []
    for name, v in doc["per_clip"].items():
        reps = v["replicas"]
        check(len(reps) == doc["reps"], name)
        for r in reps:
            check(isinstance(r["success"], bool) and 0 <= r["completion"] <= 1, name)
        rows.extend(reps)
    n = sum(r["success"] for r in rows)
    check(doc["strict_pass"] == n and math.isclose(n / len(rows), doc["success_rate"]), tag)
    check(math.isclose(mean(r["completion"] for r in rows), doc["completion"], abs_tol=1e-7), tag)


def compare(a, b, tag, same_weights=True):
    keys = ["scorer_sha256", "upstream_sha256", "reps", "clips", "rule"]
    if same_weights:
        keys.extend(["weights_sha256","base_sha256","manifest_sha256"])
    keys.extend(["training_seed","randomize","training_sim_steps","controller_sha256","evaluation_sha256"])
    for k in keys:
        check(a.get(k) == b.get(k), f"{tag} 不可配对，{k} 不同")
    check({n: x["frames"] for n, x in a["per_clip"].items()} ==
          {n: x["frames"] for n, x in b["per_clip"].items()}, f"{tag} 动作/帧数不同")


def verify_run(d, order, seed, method, path):
    expected = dict(order=None if method == "joint" else order, seed=seed,
                    training_seed=seed, method=method, randomize=False)
    for k,v in expected.items():
        if k in d:
            check(d[k] == v, f"{path} 文件路径与 {k} 不符")


def routing(d, clips, method):
    """核对实际执行的修正，区分路由命中与门控接受。T7 应映射到主干槽 0。"""
    if "per_clip_executed" not in d:
        return {}
    proposed, held = d["per_clip_predicted"], d["per_clip_executed"]
    check(set(proposed) == set(held) == set(clips), method)
    correct = wins = tied = used = total = 0
    matrix = {task: [0]*7 for task in TASKS}
    for name,(task,_) in clips.items():
        t = TASKS.index(task)
        n = d["reps"] * (d["per_clip"][name]["frames"]-1)
        p, h = proposed[name], held[name]
        check(len(p) == len(h) == 7 and sum(p) == sum(h) == n and n > 0
              and all(isinstance(x,int) and x>=0 for x in p+h), f"{method} {name} 步数")
        if method == "task_id":
            check(h[(t+1)%7] == n, f"task_id {name} 调用的修正与任务编号不符")
        if method in ROUTES:
            expected = [0]*7
            for slot, count in zip(ROUTES[method],p):
                expected[slot] += count
            check(h == expected, f"{method} {name} 执行计数不符")
        matrix[task] = [x+y for x,y in zip(matrix[task],p)]
        total += n
        used += n-h[0]
        correct += p[t]
        wins += p.index(max(p)) == t
        tied += p.count(max(p)) > 1
    a = d["all_valid"]
    check(total == a["steps"] and used == a["patch_steps"] and total-used == a["trunk_steps"]
          and math.isclose(d["correction_share"], used/total), f"{method} 修正占比不符")
    return dict(correction_pct=100*used/total, switches=a["switches"],
                step_route_accuracy_pct=100*correct/total,
                macro_route_recall_pct=mean(100*matrix[t][i]/sum(matrix[t]) for i,t in enumerate(TASKS)),
                dominant_clip_accuracy_pct=100*wins/len(clips), tied_clips=tied)


def experiments(args):
    for order in ORDERS:
        clips = manifest(args.archive, order)
        for path in sorted((args.results / f"order{order}").glob("seed*/*.json")):
            match = re.fullmatch(r"seed([0-9]+)", path.parent.name)
            if match is None:
                continue
            seed = int(match[1])
            d = read(path)
            if "per_clip" not in d:  # 元信息或反事实审计另存的统计不属于评测记录
                continue
            verify_run(d, order, seed, path.stem, path)
            validate(d, clips, str(path))
            routing(d, clips, path.stem)
            yield order, seed, path.stem, d


def confusion(args, out):
    """表/图：每步与每片的候选任务混淆矩阵。指标为命中率与分类召回率。"""
    clips = manifest(args.archive, 38)
    labels = dict(clips.values())
    paths = [args.archive / f"runs/cl76/g{i}/rolling_all.json" for i in range(2)]
    a, b = map(read, paths)
    validate(a, clips, str(paths[0]))
    validate(b, clips, str(paths[1]))
    compare(a, b, "归档 g0/g1")
    counts = a["cl76"]["per_clip_predicted"]
    check(a["cl76"]["route"] == b["cl76"]["route"] == "all", "需要 CL76 rolling_all")
    check(counts == b["cl76"]["per_clip_predicted"] and set(counts) == set(clips),
          "两次归档的路由记录不一致，不能去重计算")
    # score76.py 在映射为修正编号之前记录 which，索引 0..6 对应 T1..T7。
    steps = {t: [0]*7 for t in TASKS}
    dominant = {t: [0]*7 for t in TASKS}
    details = []
    for name, (task, category) in clips.items():
        v = counts[name]
        check(len(v) == 7 and all(isinstance(x, int) and x >= 0 and x % 4 == 0 for x in v), name)
        n = sum(v)
        check(n == 4*(a["per_clip"][name]["frames"]-1) and n > 0, name)
        winner = v.index(max(v))  # 并列时取编号最小者，另外标注并列情况
        dominant[task][winner] += 1
        steps[task] = [x+y for x, y in zip(steps[task], v)]
        details.append(dict(clip=name, category=category, task=task, dominant=TASKS[winner],
                            tied=v.count(max(v)) > 1, valid_steps=n, correct_pct=100*v[TASKS.index(task)]/n,
                            **dict(zip(TASKS, v))))
    totals = list(map(sum, zip(*steps.values())))
    # valid_counts 按 [主干、修正1...6] 排列，per_clip_predicted 按 [T1...T7]。
    check(totals[-1:] + totals[:-1] == a["cl76"]["valid_counts"] == b["cl76"]["valid_counts"],
          "路由编号与 CL76 总计不符")
    table(out / "clips.csv", details)
    report = dict(order=38, training_seed=0, source=[str(p) for p in paths],
                  note="行是真实任务，列是候选任务。两份路由完全相同，只计一次。每片四副本共用参考，逐步统计包含失败后的有效控制步。")
    for unit, matrix in (("steps", steps), ("clips", dominant)):
        n = sum(map(sum, matrix.values()))
        good = sum(matrix[t][j] for j,t in enumerate(TASKS))
        report[unit] = dict(correct=good, total=n, accuracy_pct=100*good/n,
                            macro_recall_pct=mean(100*matrix[t][j]/sum(matrix[t]) for j,t in enumerate(TASKS)))
        for metric in ("counts", "row_pct"):
            rows = []
            for t, v in matrix.items():
                cells = v if metric == "counts" else [100*x/sum(v) for x in v]
                rows.append(dict(task=t, category=labels[t], n=sum(v), **dict(zip(TASKS, cells))))
            table(out / f"{unit}_{metric}.csv", rows)
    report["mean_clip_step_accuracy_pct"] = mean(x["correct_pct"] for x in details)
    report["tied_clips"] = sum(x["tied"] for x in details)
    dump(out / "summary.json", report)
    print(f"逐步路由命中率 {report['steps']['accuracy_pct']:.2f}%，最高频候选正确 {report['clips']['correct']}/40 段。")


def routes(args, out):
    """跨顺序按动作类别对齐。每份权重的参考路由只计一次，独立于修正是否执行。"""
    seeds = set(map(int,flatten(args.seeds)))
    selected = {}
    for o,s,m,d in experiments(args):
        if m == "joint" or (seeds and s not in seeds) or "per_clip_predicted" not in d:
            continue
        if (o,s) in selected:
            prev = selected[o,s]
            compare(prev,d,f"order{o}/seed{s}/{m}")
            check(prev["per_clip_predicted"] == d["per_clip_predicted"], f"order{o}/seed{s} 的候选路由不一致")
        else:
            selected[o,s] = d
    check(selected,"需要逐片 per_clip_predicted 路由统计。")
    rows, detail, stats_by_cell = [], [], defaultdict(dict)
    for (o,s),d in sorted(selected.items()):
        clips = manifest(args.archive,o)
        labels = dict(clips.values())
        trace = routing(d,clips,d.get("method"))
        detail.append(dict(order=o,seed=s,**{k:v for k,v in trace.items() if k not in ("correction_pct","switches")}))
        matrices = {unit:{t: [0]*7 for t in TASKS} for unit in ("steps","dominant_clip")}
        for name,(t,_) in clips.items():
            p = d["per_clip_predicted"][name]
            matrices["steps"][t] = [x+y for x,y in zip(matrices["steps"][t],p)]
            matrices["dominant_clip"][t][p.index(max(p))] += 1
        for unit,matrix in matrices.items():
            for t,cells in matrix.items():
                n = sum(cells)
                for k,x in zip(TASKS,cells):
                    pct = 100*x/n
                    rows.append(dict(order=o,seed=s,unit=unit,true_stage=t,predicted_stage=k,
                                     true_category=labels[t],predicted_category=labels[k],count=x,total=n,row_pct=pct))
                    stats_by_cell[unit,labels[t]+"_to_"+labels[k]+"_pct"][o,s] = pct
        for key,v in detail[-1].items():
            if key not in ("order","seed"):
                stats_by_cell["router",key][o,s] = v
    by_order, overall = summaries(stats_by_cell)
    table(out/"records.csv",detail)
    table(out/"matrix.csv",rows)
    table(out/"by_order.csv",by_order)
    table(out/"overall.csv",overall)
    print(f"路由混淆矩阵按权重去重，共 {len(detail)} 组。")


def category_rows(order, seed, method, record, doc, clips):
    for task in TASKS:
        names = [name for name,v in clips.items() if v[0] == task]
        category = clips[names[0]][1]
        reps = [r for n in names for r in doc["per_clip"][n]["replicas"]]
        passed = sum(r["success"] for r in reps)
        yield dict(order=order, seed=seed, method=method, record=record, category=category,
                   label=LABELS[category], stage=task if method != "joint" else None, clips=len(names), passed=passed, total=len(reps),
                   strict_pct=100*passed/len(reps), completion_pct=100*mean(r["completion"] for r in reps))


def categories(args, out):
    """补充七类动作的结果，按真实语义类别对齐不同顺序，不把 GPU 重复当成种子。"""
    clips = manifest(args.archive, 38)
    rows = []
    for method, rec, doc in archived(args.archive):
        validate(doc, clips, method)
        rows.extend(category_rows(38, 0, method, rec, doc, clips))
    table(out / "archive_records.csv", rows)
    by_category = defaultdict(list)
    for r in rows:
        by_category[r["method"], r["category"]].append(r)
    table(out / "archive_means.csv", (
        dict(method=m, category=c, label=LABELS[c], clips=items[0]["clips"], repeats=len(items),
             strict_pct=mean(x["strict_pct"] for x in items),
             completion_pct=mean(x["completion_pct"] for x in items))
        for (m,c),items in by_category.items()))
    fresh = []
    for order, seed, method, doc in experiments(args):
        fresh.extend(category_rows(order, seed, method, "new", doc, manifest(args.archive, order)))
    for seed,doc in sorted(joints(args).items()):
        fresh.extend(category_rows("shared", seed, "joint", "new", doc, clips))
    table(out / "new_records.csv", fresh, list(rows[0]))
    print(f"七类动作统计完成，归档 {len(rows)//7} 份，新评测 {len(fresh)//7} 份。")


def oracle(args, out):
    """对照正确任务编号与 Never，按片段统计通过副本数降低、持平或升高。"""
    pairs = defaultdict(dict)
    seeds = set(map(int,flatten(args.seeds)))
    for order, seed, method, doc in experiments(args):
        if seeds and seed not in seeds:
            continue
        if method in ("never", "task_id"):
            pairs[order, seed][method] = doc
    counts, rows = [], []
    for (order, seed), pair in pairs.items():
        if set(pair) != {"never", "task_id"}:
            continue
        a, b = pair["never"], pair["task_id"]
        compare(a, b, f"order{order}/seed{seed}")
        group = []
        for clip, (task, cat) in manifest(args.archive, order).items():
            base, corrected = (x["per_clip"][clip]["replicas"] for x in (a,b))
            p, q = (sum(r["success"] for r in x) for x in (base, corrected))
            gain = mean(r["completion"] for r in corrected)-mean(r["completion"] for r in base)
            group.append(dict(order=order, seed=seed, clip=clip, category=cat, task=task, has_patch=task!="T7",
                              never_passes=p, task_id_passes=q, delta_passes=q-p, delta_completion_pp=100*gain,
                              strict_worse=q<p, completion_worse=gain < -1e-12))
        rows.extend(group)
        for scope, g in (("all", group), ("T1-T6", [r for r in group if r["has_patch"]]),
                         ("T7_check", [r for r in group if not r["has_patch"]])):
            n = len(g)
            counts.append(dict(order=order, seed=seed, scope=scope, clips=n,
                               strict_worse=sum(r["strict_worse"] for r in g),
                               strict_tied=sum(r["delta_passes"] == 0 for r in g),
                               strict_better=sum(r["delta_passes"] > 0 for r in g),
                               completion_worse=sum(r["completion_worse"] for r in g),
                               delta_strict_pp=25*mean(r["delta_passes"] for r in g),
                               delta_completion_pp=mean(r["delta_completion_pp"] for r in g)))
    check(bool(counts), "需要同一顺序和训练种子下的 task_id.json 与 never.json。不能用 Always 代替。")
    table(out / "clips.csv", rows)
    table(out / "summary.csv", counts)
    metrics = defaultdict(dict)
    for x in counts:
        for key in ("strict_worse","strict_better","strict_tied","completion_worse","delta_strict_pp",
                    "delta_completion_pp"):
            metrics[x["scope"],key][x["order"],x["seed"]] = x[key]
    by_order, overall = summaries(metrics)
    table(out / "by_order.csv", by_order)
    table(out / "overall.csv", overall)
    dump(out / "definition.json", dict(
        direction="task_id 减 Never。每段 4 个副本中严格通过数减少算作变差，平均完成度下降单独统计。",
        control="T7 无历史修正，两臂均用主干。若有差异应核对数值与仿真设置。报告全部 40 段和仅 T1–T6 两种分母。",
        missing_pairs=[dict(order=k[0],seed=k[1],missing=sorted({"never","task_id"}-p.keys()))
                       for k,p in pairs.items() if len(p) != 2]))
    print(f"已配对 {len(counts)//3} 组 task_id 与 Never，逐片统计见 clips.csv。")


def joints(args):
    """联合训练不依赖任务顺序，每个训练种子只计一套模型。"""
    found = {}
    for path in sorted((args.results / "joint").glob("seed*.json")) + sorted((args.results / "joint").glob("seed*/joint.json")):
        key = path.parent.name if path.stem == "joint" else path.stem
        if not re.fullmatch(r"seed[0-9]+", key):
            continue
        seed = int(key[4:])
        doc = read(path)
        verify_run(doc, None, seed, "joint", path)
        validate(doc, manifest(args.archive, 38), str(path))
        check(seed not in found, f"联合训练 seed {seed} 重复")
        found[seed] = doc
    return found


def protocol(args, out):
    """补充等预算联合训练对照。指标为严格通过率和同种子差值，跨论文差值仅作描述。"""
    data = {(m,rec):d for m,rec,d in archived(args.archive)}
    ps = [102,90,100]
    baseline = [100*n/160 for n in ps]
    def rate(method):
        return mean(d["strict_pass"]*100/d["total"] for (m,_),d in data.items() if m == method)
    rows = [
        ("训练数据", "40 段 LAFAN1，同一策略联合训练", "40 段 LAFAN1，7 组顺序训练", "统一使用 PGG 的 40 段动作清单及同一个评分器"),
        ("训练预算", "3,500 次迭代", "7 × 500 次迭代", "比较同总迭代数，同时记录实际耗时和环境步数"),
        ("训练种子", "1、2、3", "0；两份同权重重复评测", "按相同训练种子配对，分别报告不同任务顺序"),
        ("严格指标", "局部高度 0.25 m、骨盆倾角 1 rad，含首帧校正", "同名阈值与首帧校正，按本地 CL38 代码评测", "核对上游判定函数与数据版本，四副本不是四个独立训练种子"),
        ("评测随机化", "关闭域随机化和观测噪声", "score38.py 使用 randomize=False", "保持两臂一致"),
        ("模型资源", "9,116,477 参数的单策略", "同维主干，另有六组修正和冻结的世界模型", "相同训练预算不表示存储和推理代价相等"),
        ("严格通过率", f"{mean(baseline):.2f}% ± {stdev(baseline):.2f}%（训练种子样本标准差）",
         f"Never {rate('never'):.2f}%，PGG-stay {rate('stay'):.2f}%（重复评测均值）", "新结果见同种子联合训练与顺序训练的配对差值"),
    ]
    table(out / "protocol.csv", (dict(item=k, ps01_baseline=p, pgg_archive=q, matched_test=r) for k,p,q,r in rows))
    dump(out / "context.json", dict(
        ps01=dict(source="ICML/1/ps01_paper_source/sections/experiments.tex 表 tab:main 和 appendix.tex 表 tab:perseed",
                  experiments_sha256="5ab73977d3c5fc626fa5e0fc9969589c80fc93ec42c8a5d375c54781f0ae503a",
                  appendix_sha256="ebd8efa67fbea0db1dddbf4b7f49d3ea7c999615cd1369d6578c02a0aa3e6cad",
                  seeds=[1,2,3], passes=ps, total_per_seed=160, strict_pct=baseline,
                  mean_pct=mean(baseline), sample_sd_pct=stdev(baseline)),
        pgg_archive=dict(seed=0, never_pct=rate("never"), stay_pct=rate("stay"),
                         stay_minus_never_pp=rate("stay")-rate("never")),
        interpretation="现有数据能显示同权重下门控相对主干的变化，不能把两篇论文的差额归因于门控。"
                       "按种子分解 PGG − 联合训练 = (PGG − 顺序主干) + (顺序主干 − 联合训练)。后项还包含训练方案差异。"))
    grouped = defaultdict(dict)
    joint = joints(args)
    for order, seed, method, d in experiments(args):
        if method in ("stay", "joint", "never"):
            grouped[order,seed][method] = d
    matched = []
    for (order,seed), group in sorted(grouped.items()):
        j = group.get("joint",joint.get(seed))
        if not j or not {"stay","never"} <= set(group):
            continue
        a, b = group["stay"], group["never"]
        compare(a,b,"PGG vs Never")
        compare(a,j,"PGG vs Joint",False)
        s,n,q = (100*z["strict_pass"]/z["total"] for z in (a,b,j))
        matched.append(dict(order=order, seed=seed, stay_pct=s, never_pct=n, joint_pct=q, stay_minus_never_pp=s-n,
                            never_minus_joint_pp=n-q, stay_minus_joint_pp=s-q))
    table(out / "paired.csv", matched, ["order","seed","stay_pct","never_pct","joint_pct",
                                       "stay_minus_never_pp","never_minus_joint_pp","stay_minus_joint_pp"])
    print(f"PS01 原版 {mean(baseline):.2f}% ± {stdev(baseline):.2f}%，新联合训练已配对 {len(matched)} 组。")


def flatten(args):
    return [part for item in (args or []) for part in re.split(r"[,\s]+",item) if part]


def stats(v):
    return dict(n=len(v), mean=mean(v), sample_sd=stdev(v) if len(v)>1 else None)


def summaries(values):
    # 先按顺序在独立训练种子间算分布，再在共同的种子上分别平均五种顺序。
    per_order, pooled = [], []
    for (method, metric), grid in sorted(values.items()):
        complete = True
        seeds = sorted({s for _,s in grid})
        for order in sorted({o for o,_ in grid}):
            v = [grid[order,s] for s in seeds if (order,s) in grid]
            per_order.append(dict(method=method, metric=metric, order=order, **stats(v)))
            complete &= len(v)==len(seeds)
        if sorted({o for o,_ in grid}) != list(ORDERS) or not complete or len(seeds)<3:
            continue
        by_seed = [mean(grid[o,s] for o in ORDERS) for s in seeds]
        by_order = [mean(grid[o,s] for s in seeds) for o in ORDERS]
        pooled.append(dict(method=method, metric=metric, orders=len(ORDERS), seeds=len(seeds),
                           mean=mean(by_seed), sd_seed_means=stdev(by_seed),
                           sd_order_means=stdev(by_order), sd_all_cells_descriptive=stdev(grid.values())))
    return per_order, pooled


def summary(args, out):
    """五顺序 × 至少三训练种子。严格通过率、完成度、逐类通过率和配对差值。"""
    seeds = sorted(set(map(int,flatten(args.seeds))))
    expected = set(flatten(args.methods))
    grid = {}
    joint = joints(args)
    paths = defaultdict(set)
    for order, seed, method, d in experiments(args):
        if method == "joint":
            if seed in joint:
                check(joint[seed]["weights_sha256"] == d["weights_sha256"] and
                      joint[seed]["strict_pass"] == d["strict_pass"], f"联合训练 seed {seed} 有多份独立结果")
            joint[seed] = d
            continue
        if seeds and seed not in seeds:
            continue
        if expected and method not in expected:
            continue
        grid[order,seed,method] = d
        paths[order,seed].add(method)
    check(grid, "未找到新的评测记录。归档 GPU 重复不计入训练种子。")
    if not seeds:
        seeds = sorted({s for _,s,_ in grid})
    if not expected:
        expected = {m for _,_,m in grid}
        if joint:
            expected.add("joint")
    include_joint = "joint" in expected
    expected.discard("joint")
    missing = [dict(order=o,seed=s,method=m) for o in ORDERS for s in seeds for m in sorted(expected)
               if (o,s,m) not in grid]
    if include_joint:
        missing.extend(dict(order="shared",seed=s,method="joint") for s in seeds if s not in joint)
    records, metrics = [], defaultdict(dict)
    seen = {}
    for (o,s),methods in sorted(paths.items()):
        scope = f"order{o}/seed{s}"
        ref = grid[o,s,sorted(methods)[0]]
        clips = manifest(args.archive,o)
        h = ref["weights_sha256"]
        check(h not in seen or seen[h] == (o,s), f"重复权重不能作为另一个训练种子或顺序计入。{scope} 与 {seen.get(h)}")
        seen[h]=(o,s)
        for m in sorted(methods):
            d = grid[o,s,m]
            compare(ref, d, scope+" "+m)
            if "per_clip_predicted" in ref:
                check(ref["per_clip_predicted"] == d["per_clip_predicted"], scope+" "+m+" 的候选路由不同")
            p = 100*d["strict_pass"]/d["total"]
            c = 100*d["completion"]
            trace = routing(d, clips, m)
            records.append(dict(order=o, seed=s, method=m, passes=d["strict_pass"], total=d["total"],
                                strict_pct=p, completion_pct=c, correction_pct=trace.get("correction_pct"),
                                switches=trace.get("switches"), weights_sha256=h))
            metrics[m, "strict_pct"][o,s] = p
            metrics[m, "completion_pct"][o,s] = c
            for key,x in trace.items():
                metrics[m,key][o,s] = x
            for r in category_rows(o,s,m,"new",d,clips):
                metrics[m,"strict_pct_"+r["category"]][o,s]=r["strict_pct"]
                metrics[m,"completion_pct_"+r["category"]][o,s]=r["completion_pct"]
            if include_joint and s in joint and m in ("never", "stay"):
                compare(d, joint[s], scope+" joint", False)
                metrics[m+"_minus_joint","delta_strict_pp"][o,s]=p-100*joint[s]["success_rate"]
                metrics[m+"_minus_joint","delta_completion_pp"][o,s]=c-100*joint[s]["completion"]
        contrasts = [("stay",m) for m in methods if m != "stay"]
        contrasts.extend((m,"never") for m in ("always","fixed456","task_id","true_gate","hindsight"))
        contrasts.extend([("fixed456","always"),("hindsight","fixed456"),("task_id","always")])
        for a,b in contrasts:
            if a in methods and b in methods:
                for key,metric in (("success_rate","delta_strict_pp"),("completion","delta_completion_pp")):
                    metrics[a+"_minus_"+b,metric][o,s]=100*(grid[o,s,a][key]-grid[o,s,b][key])
    per_order, pooled = summaries(metrics)
    complete = len(seeds)>=3 and not missing
    if include_joint:
        js = [joint[s] for s in seeds if s in joint]
        check(len(set(d["weights_sha256"] for d in js)) == len(js), "联合训练的不同种子使用了相同权重")
        joint_groups = defaultdict(list)
        for s in seeds:
            if s not in joint:
                continue
            d = joint[s]
            joint_groups["strict_pct"].append(100*d["success_rate"])
            joint_groups["completion_pct"].append(100*d["completion"])
            for r in category_rows("shared",s,"joint","new",d,manifest(args.archive,38)):
                for key in ("strict_pct","completion_pct"):
                    joint_groups[key+"_"+r["category"]].append(r[key])
            records.append(dict(order="shared",seed=s,method="joint",passes=d["strict_pass"],total=d["total"],
                                strict_pct=100*d["success_rate"], completion_pct=100*d["completion"],
                                correction_pct=None,switches=None,weights_sha256=d["weights_sha256"]))
        for metric,v in joint_groups.items():
            result = stats(v)
            per_order.append(dict(method="joint",metric=metric,order="shared",**result))
            if len(v) >= 3 and len(v) == len(seeds):
                pooled.append(dict(method="joint",metric=metric,orders=1,seeds=len(v),mean=result["mean"],
                                   sd_seed_means=result["sample_sd"],sd_order_means=None,
                                   sd_all_cells_descriptive=result["sample_sd"]))
    table(out / "records.csv", records)
    table(out / "by_order.csv", per_order)
    table(out / "overall.csv", pooled)
    dump(out / "coverage.json", dict(orders=ORDERS, seeds=seeds, methods=sorted(expected),
         joint=include_joint, missing=missing, complete=complete,
         note="单顺序以训练种子为单位，样本标准差用 n−1。总体均值等权平均五种顺序和共同训练种子。"
              "sd_seed_means 为先在每个种子内平均五种顺序后的样本标准差，sd_order_means 反之。"
              "sd_all_cells_descriptive 只描述各组合离散度。联合训练每个种子只计一份。同卡/跨卡评测重复不算新种子。"))
    print(f"汇总 {len(records)} 份独立方法记录，训练种子 {seeds}，缺失 {len(missing)} 组，完整性 {complete}。")
    if args.require_complete and not complete:
        raise SystemExit("五顺序 × 至少三训练种子未完成，见 coverage.json。")


ACTIONS = {fn.__name__: fn for fn in (confusion, categories, oracle, protocol, summary, routes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--action", choices=ACTIONS, required=True)
    parser.add_argument("--methods", nargs="+", help="汇总必须包含的方法，逗号或空格分隔")
    parser.add_argument("--seeds", nargs="+", help="汇总必须包含的训练种子，逗号或空格分隔")
    parser.add_argument("--require-complete", action="store_true", help="汇总缺少组合或训练种子不足三个时报错")
    args = parser.parse_args()
    args.archive = args.archive.resolve()
    args.results = args.results.resolve()
    out = args.results / "reports" / args.action
    check(args.archive != args.results and args.archive not in out.resolve().parents, "输出目录必须位于原件目录以外")
    out.mkdir(parents=True, exist_ok=True)
    ACTIONS[args.action](args, out)


if __name__ == "__main__":
    main()
