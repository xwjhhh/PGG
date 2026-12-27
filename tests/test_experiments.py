"""CPU 自测。只用临时目录和归档，测试串行顺序、分支对齐、门控及汇总规则。"""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"lib")]
import run
import report
import heldout
import true_gain
import supplement

try:
    import torch
    import controller
except ImportError:
    torch = None


def config():
    return run.read(ROOT/"tasks.json")


def toy_capture():
    # 时刻 0 选 T1，32 选 T2，64 选 T3。预测需取下一边界的同源值。
    return dict(mode="gain_accuracy", gamma=.99, names=["walk"], lengths=[83],
                trace=[[[0,1,0,0,1,1,0,0]], [[1,2,.2,0,1,1,0,1]], [[2,3,-.5,0,1,1,0,2]]],
                branches=[[[1,2]],[[2,1]],[[1,1]]], executed_returns=[[1],[2],[1]],
                audit={"first_block_aa_max_abs":0.})


class SerialTests(unittest.TestCase):
    def test_unique(self):
        cfg = config()
        run.validate(cfg)
        tasks = cfg["tasks"]
        self.assertEqual([t["id"] for t in tasks[:4]],["01","02","03","04"])
        jobs = [x for t in tasks for x in run.evaluations(cfg,t)]
        self.assertEqual(len(set(jobs)),276)
        self.assertEqual(sum(x[2]=="joint" and not x[3] for x in jobs),3)
        self.assertEqual(sum(x[2]=="gain_accuracy" for x in set(jobs)),15)
        self.assertEqual(sum(x[-1] for x in jobs),48)
        self.assertEqual(list(run.evaluations(cfg,tasks[1])),[])
        cfg["seeds"] = [0,0,1]
        self.assertRaises(ValueError,run.validate,cfg)

    def test_queue_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            a = SimpleNamespace(out=Path(temp),archive=run.ARCHIVE,gpu="0")
            q = run.Queue(a,config())
            calls = []
            def simulate(*cell):
                calls.append(cell[2])
                if cell[2]=="never":
                    raise RuntimeError("test")
            q.evaluate = simulate
            q.report = lambda name: calls.append(name)
            with self.assertRaises(RuntimeError):
                q.run(config()["tasks"][:4])
            self.assertEqual(calls, ["fixed456","confusion","never"])
            self.assertEqual(run.read(a.out/"queue.json")["state"],"stopped")

    def test_priority_before_matrix(self):
        with tempfile.TemporaryDirectory() as temp:
            a = SimpleNamespace(out=Path(temp),archive=run.ARCHIVE,gpu="0")
            q = run.Queue(a,config())
            calls = []
            q.evaluate = lambda order,seed,method,held: calls.append(method)
            q.report = calls.append
            q.run(config()["tasks"][:5])
            self.assertEqual(calls[:8],["fixed456","confusion","never","task_id","oracle",
                                        "gain_accuracy","gain","priority"])
            self.assertEqual(calls.count("priority"),1)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            a = SimpleNamespace(out=Path(temp),archive=run.ARCHIVE,gpu="0",no_graph=False)
            q = run.Queue(a,config())
            calls = []
            def fake(key, cmd):
                calls.append(key)
                if key.endswith("prepare"):
                    run.write(Path(temp)/"work/order38/seed0/train_done.json",{"seed":0})
                else:
                    run.write(cmd[cmd.index("--output")+1],dict(seed=0,method="never",total=160,strict_pass=0,completion=0))
            q.launch = fake
            q.evaluate(38,0,"never",False)
            q.evaluate(38,0,"never",False)
            self.assertEqual(len(calls),2)
            run.write(a.out/"order38/seed0/never.json",{})
            self.assertRaises(ValueError,q.evaluate,38,0,"never",False)

    def test_sign(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"blocks.csv"
            row = {"first_failure_frame_1based":None}
            doc = {"per_clip":{"walk":{"replicas":[row]}}}
            r = true_gain.summarize(doc,toy_capture(),out)
            self.assertEqual((r["tp"],r["tn"],r["no_next_boundary"]),(1,1,1))
            self.assertEqual(r["balanced_accuracy"],1.)
            self.assertEqual(r["audit"]["chosen_arm_max_abs"],0.)
            row["first_failure_frame_1based"] = 33
            r = true_gain.summarize(doc,toy_capture(),out)
            self.assertEqual((r["n"],r["post_failure_excluded"]),(1,1))
            self.assertIsNone(r["balanced_accuracy"])
            bad = toy_capture()
            bad["trace"][1][0][-1] = 4
            self.assertRaises(ValueError,true_gain.summarize,doc,bad,out)

    def test_stats(self):
        grid = {(o,s): 10*s for o in report.ORDERS for s in range(3)}
        rows, total = report.summaries({("never","strict_pct"):grid})
        self.assertEqual(len(rows),5)
        self.assertEqual(rows[0]["sample_sd"],10)
        self.assertEqual(total[0]["sd_seed_means"],10)
        grid.pop((38,0))
        self.assertFalse(report.summaries({("never","strict_pct"):grid})[1])

    def test_heldout_manifest(self):
        data = heldout.check_index(ROOT,ROOT/"manifests/humantracker.json",run.digest,False)
        self.assertEqual(len(data["clips"]),2500)
        self.assertEqual(len({r["category"] for r in data["clips"]}),4)
        if run.ARCHIVE.is_dir():
            self.assertEqual(run.digest(run.ARCHIVE/"upstream/humantracker/eval/core/termination_metrics.py"),data["upstream_sha256"])
            self.assertEqual(run.digest(run.ARCHIVE/"data/g1_description/g1_29dof.xml"),data["mjcf_sha256"])

    @unittest.skipUnless(run.ARCHIVE.is_dir(),"无同级归档")
    def test_priority_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            pilot = folder/"order38/seed0"
            reports = folder/"reports"
            for name in ("priority","oracle","confusion","gain"):
                (reports/name).mkdir(parents=True)
            a = SimpleNamespace(archive=run.ARCHIVE,results=folder,seeds=[0,1,2])
            def rows():
                with (reports/"priority/overview.csv").open(encoding="utf-8-sig") as stream:
                    return list(csv.DictReader(stream))
            report.confusion(a,reports/"confusion")
            supplement.priority(a,reports/"priority")
            check = rows()
            self.assertEqual(check[0]["数值"],"")
            self.assertEqual(check[0]["状态"],"待运行")
            self.assertEqual(check[4]["数值"],"40")
            raw = next(report.archived(a.archive))[2]
            raw.update(order=38, seed=0, training_seed=0, randomize=False, correction_share=.25)
            for name in ("fixed456","never","task_id"):
                run.write(pilot/(name+".json"),dict(raw,method=name))
            report.oracle(SimpleNamespace(archive=a.archive,results=folder,seeds=["0,1,2"]),reports/"oracle")
            r = {"per_clip":{"walk":{"replicas":[{"first_failure_frame_1based":None}]}}}
            labels = true_gain.summarize(r,toy_capture(),pilot/"gain_accuracy.blocks.csv")
            run.write(pilot/"gain_accuracy.json",dict(raw,method="gain_accuracy",paired=labels))
            supplement.gain(a,reports/"gain")
            supplement.priority(a,reports/"priority")
            check = rows()
            self.assertEqual(float(check[2]["数值"]),25)
            self.assertEqual(check[5]["数值"],"0")
            self.assertEqual(check[5]["状态"],"已统计")
            self.assertEqual(float(check[8]["数值"]),100)
            with (reports/"gain/prediction.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),9)

    @unittest.skipUnless(run.ARCHIVE.is_dir(),"无同级归档")
    def test_archived(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            a = SimpleNamespace(archive=run.ARCHIVE,results=out)
            report.confusion(a,out)
            result = run.read(out/"summary.json")
            self.assertEqual(result["clips"]["correct"],40)
            self.assertEqual(result["steps"]["correct"],1526304)
            self.assertEqual(result["steps"]["total"],1764400)


@unittest.skipIf(torch is None,"门控 CPU 测试需要 PyTorch")
class GateTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(controller.DIRECT["fixed456"],[0,0,0,4,5,6,0])
        self.assertEqual(controller.DIRECT["hindsight"][4],6)
        self.assertEqual(set(run.groups(config())), controller.METHODS)

    def test_credit(self):
        credit = torch.zeros(2,7)
        observed = torch.tensor([4,4])
        boundary = torch.tensor([True,True])
        for delta in ([2.,-3.],[-1.,1.]):
            controller.update_credit(credit,observed,boundary,torch.tensor(delta),False)
        self.assertEqual(credit[:,4].tolist(), [1.,-2.])
        controller.update_credit(credit,observed,boundary,torch.tensor([-1.,float("nan")]),True)
        self.assertEqual(credit[:,4].tolist(),[-1.,-2.])
        self.assertEqual(credit[:,0].sum(),0)

    def test_dwell_and_reference(self):
        cls = controller.controller_type(SimpleNamespace(BenefitGate=object))
        gate = cls.__new__(cls)
        gate.method = "dwell"
        gate.age, gate.previous = torch.tensor([0]),torch.tensor([-1])
        def choose(stage):
            return gate.choose_direct(torch.tensor([stage]),torch.tensor([stage+1]),torch.tensor([True])).item()
        self.assertEqual([choose(3) for _ in range(32)], [0]*31+[4])
        self.assertEqual(choose(4),0)
        gate.method = "reference"
        gate.held,gate.agree = torch.tensor([0]),torch.tensor([False])
        self.assertEqual(choose(3),0)
        gate.agree.fill_(True)
        self.assertEqual(choose(3),4)
        gate.method="task_id"
        gate.labels=torch.tensor([6])
        self.assertEqual(choose(2),6)

    def test_gate_trace_padding(self):
        tr = torch.zeros(4,2,8)
        tr[:,1,3]=1
        tr[2:,1,0]=5
        m = controller.trace_metrics(SimpleNamespace(trace=tr,lengths=torch.tensor([4,2]),method="always",step=4),["x","y"])
        self.assertEqual(m["all_valid"]["steps"],6)
        self.assertEqual(m["per_clip_predicted"]["y"],[2,0,0,0,0,0,0])
        self.assertEqual(m["all_valid"]["patch_steps"],2)


if __name__ == "__main__":
    unittest.main()
