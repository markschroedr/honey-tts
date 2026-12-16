"""Train the guided six-jump decoder directly on saved teacher states, starting from stock weights."""

import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
import distill as d
from teacher import OUT, ROOT as WEIGHTS

POINTS = d.student_points(6)
JUMPS = list(zip(POINTS, POINTS[1:]))


def dataset(files):
    n = 0
    for f in files:
        with np.load(f) as z:
            n += len(z["line"])
    data = {}
    offset = 0
    for f in files:
        with np.load(f) as z:
            count = len(z["line"])
            for k in ("line", "mu", "cond", "targets"):
                x = torch.from_numpy(z[k])
                if k not in data:
                    data[k] = torch.empty((n, *x.shape[1:]), dtype=x.dtype)
                data[k][offset : offset + count].copy_(x)
            offset += count
    assert offset == n
    return data


def train(a):
    torch.set_num_threads(3)
    torch.manual_seed(1122)
    torch.cuda.set_per_process_memory_fraction(
        9.0e9 / torch.cuda.get_device_properties(0).total_memory
    )
    files = sorted(OUT.glob("b48-*.npz"))
    if a.shards:
        files = files[: a.shards]
    data = dataset(files)
    lines = data.pop("line").long()
    valid = lines % 23 == 0
    tr = torch.where(~valid)[0]
    va = torch.where(valid)[0]
    va = va[torch.randperm(len(va))[:1024]]
    assert len(va) and len(tr) >= a.batch
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=a.resume)
    args = {**vars(a), "files": [f.name for f in files], "points": POINTS}
    state = None
    start_step = 0
    available = ~valid
    if a.resume:
        initial = json.loads((run / "args.json").read_text())
        assert args["files"][: len(initial["files"])] == initial["files"]
        assert all(args[k] == initial[k] for k in ("batch", "lr", "steps", "points"))
        state = torch.load(run / "pause.pt", map_location="cpu", weights_only=True)
        start_step = state["step"]
        va = state["va"]
        seen = state["seen"]
        assert valid[va].all() and not valid[seen].any()
        available[seen] = False
    (run / ("resume.json" if a.resume else "args.json")).write_text(json.dumps(args))
    # Cover unseen sentences first; never repeat patches just because new shards arrived.
    _, first, counts = np.unique(lines.numpy(), return_index=True, return_counts=True)
    first = torch.from_numpy(first + np.random.default_rng(1).integers(counts))
    first = first[available[first]]
    if a.resume:
        first = first[~torch.isin(lines[first], torch.unique(lines[seen]))]
    available[first] = False
    rest = torch.where(available)[0]
    order = torch.cat(
        [first[torch.randperm(len(first))], rest[torch.randperm(len(rest))]]
    )
    print(
        "lines",
        len(torch.unique(lines[tr])),
        "held-out lines",
        len(torch.unique(lines[valid])),
        "training patches",
        len(tr),
        "validation patches",
        len(va),
        "start step",
        start_step,
        flush=True,
    )
    net, _ = d.load_estimator(WEIGHTS, "cuda")
    net.float().train()
    opt = torch.optim.AdamW(
        net.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99), fused=True
    )

    def get(ix):
        mu, cond, states = (
            data[k][ix].to("cuda", torch.float32) for k in ("mu", "cond", "targets")
        )
        return mu, cond, states.unbind(1)

    @torch.no_grad()
    def evaluate():
        net.eval()
        errors = []
        with torch.autocast("cuda", torch.bfloat16):
            for ix in va.split(96):
                mu, cond, ys = get(ix)
                pred = d.student_sample(net, ys[0], mu, cond, 6)
                errors.append(
                    (pred - ys[-1]).norm(dim=(1, 2))
                    / ys[-1].norm(dim=(1, 2)).clamp_min(1e-6)
                )
        net.train()
        r = torch.cat(errors)
        return r.median().item(), r.quantile(0.95).item()

    def save(name):
        tmp = run / (name + ".partial")
        save_file(
            {
                d.PREFIX + k: v.detach().to("cpu", torch.bfloat16)
                for k, v in net.state_dict().items()
            },
            tmp,
        )
        os.replace(tmp, run / (name + ".safetensors"))

    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best = state["best"]
        del state
        med, p95 = evaluate()
        print("resumed median/p95", med, p95, flush=True)
    else:
        best, p95 = evaluate()
        print("stock six jumps median/p95", best, p95, flush=True)
    start = time.monotonic()
    cursor = 0
    end_step = a.pause_at or a.steps
    if a.pause_at:
        assert (
            not a.resume
            and end_step < a.steps
            and end_step * a.batch <= len(order)
            and end_step % a.every == 0
        )
    with (run / "log.jsonl").open("a" if a.resume else "w") as log:
        for step in range(start_step + 1, end_step + 1):
            lr = (
                a.lr
                * min(step / 200, 1)
                * (0.5 + 0.5 * math.cos(math.pi * step / a.steps))
            )
            opt.param_groups[0]["lr"] = lr
            if cursor + a.batch > len(order):
                order = tr[torch.randperm(len(tr))]
                cursor = 0
            mu, cond, ys = get(order[cursor : cursor + a.batch])
            cursor += a.batch
            opt.zero_grad(set_to_none=True)
            seg = 0
            for j, (u, v) in enumerate(JUMPS):
                with torch.autocast("cuda", torch.bfloat16):
                    y = d.student_step(net, ys[j], mu, cond, u, v)
                    loss = F.mse_loss(y, ys[j + 1]) / 6
                loss.backward()
                seg = seg + loss.detach()
            with torch.autocast("cuda", torch.bfloat16):
                y = d.student_sample(net, ys[0], mu, cond, 6)
                roll = F.mse_loss(y, ys[-1])
            roll.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 50 == 0 or step in (1, 10, a.steps) or step % a.every == 0:
                r = dict(
                    step=step,
                    seg=seg.item(),
                    roll=roll.item(),
                    lr=lr,
                    seconds=round(time.monotonic() - start, 1),
                    reserved_GB=round(torch.cuda.max_memory_reserved() / 1e9, 2),
                )
                if step % a.every == 0 or step == a.steps:
                    med, p95 = evaluate()
                    r.update(median=med, p95=p95)
                    if med < best:
                        best = med
                        save("best")
                        r["new_best"] = True
                    if step in (end_step, 2000, 5000):
                        save(f"step{step}")
                msg = json.dumps(r)
                print(msg, flush=True)
                print(msg, file=log, flush=True)
    if a.pause_at:
        torch.save(
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                step=end_step,
                best=best,
                va=va,
                seen=order[:cursor],
            ),
            run / "pause.partial",
        )
        os.replace(run / "pause.partial", run / "pause.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=28)
    p.add_argument("--shards", type=int)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--pause-at", type=int)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
