import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from egitim import model_kur, olasilik
from veri import Kume, oku


def ece(p, y, kutu=10):
    # tahmin edilen sinifin guveni ile dogrulugu arasindaki farkin agirlikli ortalamasi
    guven = np.maximum(p, 1 - p)
    dogru = (p > 0.5) == y
    sinir = np.linspace(0.5, 1, kutu + 1)
    top = 0
    for a, b in zip(sinir[:-1], sinir[1:]):
        m = (guven > a) & (guven <= b)
        if m.any():
            top += m.mean() * abs(dogru[m].mean() - guven[m].mean())
    return top


def sicaklik_bul(z, y):
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def adim():
        opt.zero_grad()
        k = torch.nn.functional.cross_entropy(z / t, y)
        k.backward()
        return k
    opt.step(adim)
    return t.item()


def olc(p, y, esik):
    tn, fp, fn, tp = confusion_matrix(y, p > esik).ravel()
    return {"dogruluk": round((tp + tn) / len(y), 4), "duyarlilik": round(tp / (tp + fn), 4),
            "ozgulluk": round(tn / (tn + fp), 4), "yanlis_alarm": int(fp), "kacan": int(fn)}


def gradcam(model, x, cihaz):
    aktivasyon, gradyan = {}, {}
    k = model.layer4
    h1 = k.register_forward_hook(lambda m, i, o: aktivasyon.__setitem__("a", o))
    h2 = k.register_full_backward_hook(lambda m, gi, go: gradyan.__setitem__("g", go[0]))
    model.eval()
    x = x[None].to(cihaz).requires_grad_(True)
    skor = model(x)[0, 1]
    model.zero_grad()
    skor.backward()
    h1.remove()
    h2.remove()
    a, g = aktivasyon["a"][0], gradyan["g"][0]
    harita = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
    harita = torch.nn.functional.interpolate(harita[None, None], size=x.shape[-2:], mode="bilinear")[0, 0]
    return (harita / (harita.max() + 1e-8)).detach().cpu().numpy(), torch.softmax(model(x), 1)[0, 1].item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kayit", default="model/resnet18.pt")
    ap.add_argument("--ek", default="")
    ap.add_argument("--gorsel", action="store_true")
    a = ap.parse_args()
    cihaz = "cuda"
    v = oku()
    model = model_kur().to(cihaz)
    model.load_state_dict(torch.load(a.kayit, map_location=cihaz))
    zd = olasilik(model, torch.utils.data.DataLoader(Kume(*v["val"]), batch_size=64), cihaz)
    zt = olasilik(model, torch.utils.data.DataLoader(Kume(*v["test"]), batch_size=64), cihaz)
    yd, yt = v["val"][1], v["test"][1]

    t = sicaklik_bul(zd, torch.from_numpy(yd))
    pd_ = (zd / t).softmax(1)[:, 1].numpy()
    pt_ham = zt.softmax(1)[:, 1].numpy()
    pt = (zt / t).softmax(1)[:, 1].numpy()
    # esigi dogrulama setinde youden j ile seciyorum, test setine bakmadan
    fpr, tpr, esikler = roc_curve(yd, pd_)
    esik = float(esikler[np.argmax(tpr - fpr)])

    sonuc = {
        "test_auroc": round(roc_auc_score(yt, pt), 4),
        "esik_0.5": olc(pt, yt, 0.5),
        "esik_dogrulama": olc(pt, yt, esik),
        "secilen_esik": round(esik, 4),
        "sicaklik": round(t, 3),
        "ece_ham": round(ece(pt_ham, yt), 4),
        "ece_sicaklik": round(ece(pt, yt), 4),
        "dogrulama_auroc": round(roc_auc_score(yd, pd_), 4),
        "dogrulama_esik_0.5": olc(pd_, yd, 0.5),
        "test": len(yt), "test_zaturre": int(yt.sum()),
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/test%s.json" % a.ek).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    np.savetxt("sonuclar/tahmin_test%s.csv" % a.ek, np.c_[yt, pt], delimiter=",", header="gercek,olasilik", comments="", fmt=["%d", "%.6f"])
    print(json.dumps(sonuc), flush=True)

    if a.gorsel:
        cm = confusion_matrix(yt, pt > esik)
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_xticks([0, 1], ["normal", "zatürre"])
        ax.set_yticks([0, 1], ["normal", "zatürre"])
        ax.set_xlabel("tahmin")
        ax.set_ylabel("gerçek")
        ax.set_title("test, eşik %.2f" % esik)
        plt.tight_layout()
        plt.savefig("sonuclar/karisiklik_matrisi.png", dpi=150)
        plt.close()

        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        for p, ad in ((pt_ham, "ham (ECE %.3f)" % sonuc["ece_ham"]), (pt, "sıcaklıklı (ECE %.3f)" % sonuc["ece_sicaklik"])):
            sinir = np.linspace(0, 1, 11)
            orta, oran = [], []
            for x0, x1 in zip(sinir[:-1], sinir[1:]):
                m = (p >= x0) & (p < x1) if x1 < 1 else (p >= x0)
                if m.sum() >= 5:
                    orta.append(p[m].mean())
                    oran.append(yt[m].mean())
            ax.plot(orta, oran, "o-", label=ad)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("tahmin edilen zatürre olasılığı")
        ax.set_ylabel("gerçek zatürre oranı")
        ax.set_title("kalibrasyon (test)")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig("sonuclar/kalibrasyon.png", dpi=150)
        plt.close()

        tahmin = pt > esik
        secim = []
        for kosul in ((yt == 1) & tahmin, (yt == 0) & ~tahmin, (yt == 0) & tahmin, (yt == 1) & ~tahmin):
            secim += list(np.where(kosul)[0][:2])
        basliklar = ["doğru zatürre"] * 2 + ["doğru normal"] * 2 + ["yanlış alarm"] * 2 + ["kaçan"] * 2
        fig, ax = plt.subplots(2, len(secim), figsize=(2.1 * len(secim), 4.4))
        for k, i in enumerate(secim):
            x, _ = Kume(*v["test"])[i]
            harita, p = gradcam(model, x, cihaz)
            ax[0, k].imshow(v["test"][0][i], cmap="gray")
            ax[0, k].set_title("%s\n#%d" % (basliklar[k], i), fontsize=8)
            ax[1, k].imshow(v["test"][0][i], cmap="gray")
            ax[1, k].imshow(harita, cmap="jet", alpha=0.4)
            ax[1, k].set_title("p=%.2f" % p, fontsize=8)
            ax[0, k].axis("off")
            ax[1, k].axis("off")
        plt.tight_layout()
        plt.savefig("sonuclar/gradcam.png", dpi=130)
        plt.close()
