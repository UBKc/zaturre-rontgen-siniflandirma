import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.metrics import roc_auc_score

from veri import Kume, oku


def model_kur():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    return m


@torch.no_grad()
def olasilik(model, yukleyici, cihaz):
    model.eval()
    p = []
    for x, _ in yukleyici:
        with torch.autocast("cuda", dtype=torch.float16):
            p.append(model(x.to(cihaz)).float().cpu())
    return torch.cat(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kayit", default="model/resnet18.pt")
    ap.add_argument("--ek", default="")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cihaz = "cuda"
    v = oku()
    egitim = torch.utils.data.DataLoader(Kume(*v["train"], artir=True), batch_size=a.batch, shuffle=True, num_workers=2, persistent_workers=True)
    dogrulama = torch.utils.data.DataLoader(Kume(*v["val"]), batch_size=64)
    model = model_kur().to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epoch * len(egitim), pct_start=0.1)
    olcek = torch.amp.GradScaler("cuda")

    gecmis = []
    en_iyi = -1
    t0 = time.time()
    for e in range(a.epoch):
        model.train()
        top = 0
        for x, y in egitim:
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = torch.nn.functional.cross_entropy(model(x.to(cihaz)), y.to(cihaz))
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
            top += kayip.item() * len(y)
        z = olasilik(model, dogrulama, cihaz)
        dk = torch.nn.functional.cross_entropy(z, torch.from_numpy(v["val"][1])).item()
        auc = roc_auc_score(v["val"][1], z.softmax(1)[:, 1].numpy())
        gecmis.append({"epoch": e + 1, "egitim_kayip": round(top / len(v["train"][1]), 4), "dogrulama_kayip": round(dk, 4), "dogrulama_auroc": round(auc, 4)})
        print(gecmis[-1], round(time.time() - t0), "sn", flush=True)
        # en iyi epoch u dogrulama kaybina gore seciyorum, auroc cok erken 0.99 a dayaniyor
        if en_iyi < 0 or dk < en_iyi:
            en_iyi = dk
            Path(a.kayit).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.kayit)
    Path("sonuclar").mkdir(exist_ok=True)
    bilgi = {"gecmis": gecmis, "en_iyi_epoch": min(gecmis, key=lambda g: g["dogrulama_kayip"])["epoch"],
             "egitim_dk": round((time.time() - t0) / 60, 1), "epoch": a.epoch, "batch": a.batch, "lr": a.lr, "seed": a.seed,
             "cihaz": torch.cuda.get_device_name(0)}
    Path("sonuclar/egitim%s.json" % a.ek).write_text(json.dumps(bilgi, indent=2), encoding="utf-8")
