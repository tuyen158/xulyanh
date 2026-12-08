"""Vẽ hình minh họa và tổng hợp bảng số liệu cho báo cáo. Đầu vào: ket_qua_tong_hop.csv, recon/"""
import json, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
import jpeg_jp2_project as P
from thuc_nghiem import get_images
import os
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": .3})
F = "fig/"
os.makedirs(F, exist_ok=True)
imgs = get_images()
df = pd.read_csv("ket_qua_tong_hop.csv")
NAMES = {"camera": "camera", "astronaut": "astronaut", "moon": "moon", "coins": "coins", "page": "page", "brick": "brick"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": .3})
F = "fig/"


imgs = get_images()
df = pd.read_csv("ket_qua_tong_hop.csv")
NAMES = {"camera": "camera", "astronaut": "astronaut", "moon": "moon", "coins": "coins", "page": "page", "brick": "brick"}

# ---- Hình: bộ dữ liệu
fig, ax = plt.subplots(2, 3, figsize=(10, 6.6))
for a, (n, im) in zip(ax.ravel(), imgs.items()):
    a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(f"{n} ({im.shape[1]}×{im.shape[0]})"); a.axis("off")
plt.tight_layout(); plt.savefig(F + "dataset.png", dpi=150); plt.close()

# ---- Hình: hàm cơ sở DCT 8x8
fig, ax = plt.subplots(8, 8, figsize=(6.4, 6.4))
for u in range(8):
    for v in range(8):
        basis = np.outer(P.C8[u], P.C8[v])   # u: tần số dọc, v: tần số ngang
        ax[u, v].imshow(basis, cmap="gray"); ax[u, v].axis("off")
plt.subplots_adjust(wspace=.08, hspace=.08); plt.savefig(F + "dct_basis.png", dpi=150); plt.close()

# ---- Hình: wavelet 5/3 hai mức
def lift53(x, axis):
    x = np.moveaxis(x, axis, 0).astype(float)
    ev, od = x[0::2], x[1::2]
    d = od - 0.5 * (ev + np.concatenate([ev[1:], ev[-1:]]))
    s = ev + 0.25 * (np.concatenate([d[:1], d[:-1]]) + d)
    return np.moveaxis(s, 0, axis), np.moveaxis(d, 0, axis)

def dwt2(x):
    L, H = lift53(x, 1)
    LL, LH = lift53(L, 0)
    HL, HH = lift53(H, 0)
    return LL, HL, LH, HH

def mallat(x, levels=2):
    out = np.zeros_like(x, dtype=float)
    cur = x.astype(float); h, w = cur.shape
    for _ in range(levels):
        LL, HL, LH, HH = dwt2(cur); hh, ww = LL.shape
        out[:hh, ww:2*ww] = np.clip(np.abs(HL) * 4, 0, 255)
        out[hh:2*hh, :ww] = np.clip(np.abs(LH) * 4, 0, 255)
        out[hh:2*hh, ww:2*ww] = np.clip(np.abs(HH) * 4, 0, 255)
        cur = LL
    out[:cur.shape[0], :cur.shape[1]] = np.clip(cur, 0, 255)
    return out

fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
ax[0].imshow(imgs["camera"], cmap="gray"); ax[0].set_title("Ảnh gốc"); ax[0].axis("off")
ax[1].imshow(mallat(imgs["camera"]), cmap="gray", vmin=0, vmax=255); ax[1].set_title("DWT 5/3 hai mức"); ax[1].axis("off")
for (x, y, t) in ((64, 64, "LL₂"), (192, 64, "HL₂"), (64, 192, "LH₂"), (192, 192, "HH₂"), (384, 128, "HL₁"), (128, 384, "LH₁"), (384, 384, "HH₁")):
    ax[1].text(x, y, t, color="#E8A33D", ha="center", va="center", fontsize=11, fontweight="bold")
plt.tight_layout(); plt.savefig(F + "wavelet.png", dpi=150); plt.close()

# ---- Hình: lưu đồ chương trình
fig = plt.figure(figsize=(10, 6)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
xs = [.085, .25, .415, .58, .745, .91]; W, H = .145, .105
def box(x, y, t, c, w=W, h=H):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.005,rounding_size=0.015", fc=c, ec="#2D4163", lw=1.2))
    ax.text(x, y, t, ha="center", va="center", fontsize=8.6, wrap=True)
def arr(p, q): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#2D4163", lw=1.3))
BL, OR, GR, YE = "#DCE9F5", "#FBE3C0", "#D6EBD5", "#FFF3B8"
rowA = [("Ảnh xám\nđầu vào", BL), ("Chia khối 8×8,\ndịch mức −128", BL), ("DCT 2D\n(Y = C·X·Cᵀ)", BL),
        ("Lượng tử hóa\n(bảng Q theo\nchất lượng)", BL), ("Zigzag,\nDPCM (DC),\nRLE (AC)", BL), ("Huffman:\nđếm số bit,\ndung lượng", BL)]
for x, (t, c) in zip(xs, rowA): box(x, .88, t, c)
for i in range(5): arr((xs[i] + W/2, .88), (xs[i+1] - W/2, .88))
box(xs[3], .60, "Giải lượng tử\n+ IDCT", OR); box(xs[2], .60, "Ảnh tái tạo\nJPEG", OR)
arr((xs[3], .88 - H/2), (xs[3], .60 + H/2)); arr((xs[3] - W/2, .60), (xs[2] + W/2, .60))
box(xs[5], .60, "Tỉ số nén\nCR = gốc / JPEG", GR); arr((xs[5], .88 - H/2), (xs[5], .60 + H/2))
box(xs[5], .34, "JPEG2000\n(Pillow/OpenJPEG)\ncùng CR", GR); arr((xs[5], .60 - H/2), (xs[5], .34 + H/2))
box(xs[4], .34, "Ảnh giải mã\nJPEG2000", GR); arr((xs[5] - W/2, .34), (xs[4] + W/2, .34))
ax.add_patch(FancyBboxPatch((.085 - W/2, .06), .91 + W/2 - (.085 - W/2), .12, boxstyle="round,pad=0.005,rounding_size=0.015", fc=YE, ec="#2D4163", lw=1.2))
ax.text(.5, .12, "Đánh giá và so sánh: dung lượng, CR, MSE, PSNR, SSIM, biên Canny (P/R/F1), gradient Sobel → CSV và biểu đồ", ha="center", va="center", fontsize=9.3)
ax.plot([xs[0], xs[0]], [.88 - H/2, .18], color="#2D4163", lw=1.3); arr((xs[0], .20), (xs[0], .18)); ax.text(xs[0] + .008, .5, "ảnh gốc", fontsize=8.6, rotation=90, va="center")
arr((xs[2], .60 - H/2), (xs[2], .18)); arr((xs[4], .34 - H/2), (xs[4], .18))
plt.savefig(F + "luu_do.png", dpi=150); plt.close()

# ---- Hình: R-D theo từng ảnh
fig, ax = plt.subplots(2, 3, figsize=(10, 6))
for a, n in zip(ax.ravel(), imgs):
    for m, mk, c in (("JPEG", "o-", "#C0392B"), ("JPEG2000", "s-", "#2471A3")):
        d = df[(df.image == n) & (df.method == m)].sort_values("q")
        a.plot(d.bpp, d.psnr, mk, color=c, label=m, ms=4)
    a.set_title(n); a.set_xlabel("bpp"); a.set_ylabel("PSNR (dB)")
ax[0, 0].legend(); plt.tight_layout(); plt.savefig(F + "rd_images.png", dpi=150); plt.close()

# ---- Hình: trung bình theo CR
g = df.groupby(["q", "method"])[["cr", "psnr", "f1", "grad_mse", "precision", "recall"]].mean().reset_index()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for col, a, yl in (("psnr", ax[0], "PSNR trung bình (dB)"), ("f1", ax[1], "F1 biên Canny trung bình"), ("grad_mse", ax[2], "MSE gradient Sobel trung bình")):
    for m, mk, c in (("JPEG", "o-", "#C0392B"), ("JPEG2000", "s-", "#2471A3")):
        d = g[g.method == m].sort_values("cr"); a.plot(d.cr, d[col], mk, color=c, label=m, ms=4)
    a.set_xscale("log"); a.set_xticks([5, 10, 20, 40, 60]); a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.minorticks_off(); a.set_xlabel("Tỉ số nén CR"); a.set_ylabel(yl)
ax[2].set_yscale("log"); ax[0].legend(); plt.tight_layout(); plt.savefig(F + "mean_curves.png", dpi=150); plt.close()

# ---- Hình: so sánh cục bộ + biên
def best_crop(img, h, w, step=16):
    gm = P.sobel_mag(img); best = (-1, 0, 0)
    for y in range(0, img.shape[0] - h + 1, step):
        for x in range(0, img.shape[1] - w + 1, step):
            s = gm[y:y+h, x:x+w].mean()
            if s > best[0]: best = (s, y, x)
    return best[1], best[2]

def compare(name, q, h, w, out):
    img = imgs[name]; y, x = best_crop(img, h, w)
    rec = {m: cv2.imread(f"recon/{name}_{q}_{m}.png", 0) for m in ("JPEG", "JPEG2000")}
    sets = [("Ảnh gốc", img), (f"JPEG (Q={q})", rec["JPEG"]), ("JPEG2000", rec["JPEG2000"])]
    fig, ax = plt.subplots(2, 3, figsize=(10, 3.3 * 2 * h / w + 1.2) if w > h else (10, 7.4))
    for j, (t, im) in enumerate(sets):
        ax[0, j].imshow(im[y:y+h, x:x+w], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax[0, j].set_title(t); ax[0, j].axis("off")
        ax[1, j].imshow(P.canny(im)[y:y+h, x:x+w], cmap="gray", interpolation="nearest"); ax[1, j].set_title("Biên Canny"); ax[1, j].axis("off")
    plt.tight_layout(); plt.savefig(F + out, dpi=150); plt.close(); return (y, x)
pos_cam = compare("camera", 10, 128, 128, "cmp_camera.png")
pos_page = compare("page", 10, 96, 192, "cmp_page.png")

# ---- Hình: bản đồ sai khác
fig, ax = plt.subplots(1, 2, figsize=(9, 4.6)); img = imgs["camera"]
for a, m in zip(ax, ("JPEG", "JPEG2000")):
    r = cv2.imread(f"recon/camera_10_{m}.png", 0); a.imshow(np.abs(img.astype(int) - r.astype(int)), cmap="hot", vmin=0, vmax=40)
    a.set_title(f"|Gốc − {m}|, Q=10, MSE = {P.mse(img, r):.1f}"); a.axis("off")
plt.tight_layout(); plt.savefig(F + "err_camera.png", dpi=150); plt.close()

# ---- Bảng số liệu -> JSON
def f(x, d=2): return f"{x:.{d}f}".replace(".", ",")
T = {}
T["dataset"] = [[n, f"{im.shape[1]}×{im.shape[0]}", f"{im.size:,}".replace(",", "."), desc] for (n, im), desc in zip(imgs.items(), [
    "Chân dung ngoài trời, nhiều biên và vùng mịn", "Ảnh chụp phi hành gia (đã chuyển sang xám), nhiều vùng màu mịn",
    "Bề mặt Mặt Trăng, ít biên, nhiều vùng gần phẳng", "Các đồng xu, biên tròn rõ nét", "Trang văn bản, biên sắc và tương phản cao", "Tường gạch, kết cấu lặp"])]
jp = df[df.method == "JPEG"].set_index(["image", "q"]); j2 = df[df.method == "JPEG2000"].set_index(["image", "q"])
T["size"] = []
for n in imgs:
    row = [n, f"{imgs[n].size:,}".replace(",", ".")]
    for q in (10, 50, 90): row.append(f"{int(jp.loc[(n, q), 'bytes']):,}".replace(",", ".") + f" ({f(jp.loc[(n, q), 'cr'], 1)}:1)")
    T["size"].append(row)
for q in (10, 50, 90):
    T[f"q{q}"] = []
    for n in imgs:
        a, b = jp.loc[(n, q)], j2.loc[(n, q)]
        T[f"q{q}"].append([n, f(a.cr, 1), f(a.mse, 1), f(b.mse, 1), f(a.psnr), f(b.psnr), f(a.ssim, 3), f(b.ssim, 3)])
    m = df[(df.q == q)].groupby("method")[["cr", "mse", "psnr", "ssim"]].mean()
    T[f"q{q}"].append(["Trung bình", f(m.loc["JPEG", "cr"], 1), f(m.loc["JPEG", "mse"], 1), f(m.loc["JPEG2000", "mse"], 1), f(m.loc["JPEG", "psnr"]), f(m.loc["JPEG2000", "psnr"]), f(m.loc["JPEG", "ssim"], 3), f(m.loc["JPEG2000", "ssim"], 3)])
G = df.groupby(["q", "method"])[["cr", "bpp", "mse", "psnr", "ssim", "precision", "recall", "f1", "grad_mse"]].mean()
T["mean"] = [[str(q), f(G.loc[(q, "JPEG"), "cr"], 1), f(G.loc[(q, "JPEG"), "bpp"], 3), f(G.loc[(q, "JPEG"), "psnr"]), f(G.loc[(q, "JPEG2000"), "psnr"]),
              f(G.loc[(q, "JPEG2000"), "psnr"] - G.loc[(q, "JPEG"), "psnr"]), f(G.loc[(q, "JPEG"), "ssim"], 3), f(G.loc[(q, "JPEG2000"), "ssim"], 3)] for q in sorted(df.q.unique())]
T["edge_mean"] = [[str(q), f(G.loc[(q, "JPEG"), "precision"], 3), f(G.loc[(q, "JPEG2000"), "precision"], 3), f(G.loc[(q, "JPEG"), "recall"], 3), f(G.loc[(q, "JPEG2000"), "recall"], 3),
                   f(G.loc[(q, "JPEG"), "f1"], 3), f(G.loc[(q, "JPEG2000"), "f1"], 3), f(G.loc[(q, "JPEG"), "grad_mse"], 0), f(G.loc[(q, "JPEG2000"), "grad_mse"], 0)] for q in sorted(df.q.unique())]
for q in (10, 50):
    T[f"edge{q}"] = []
    for n in imgs:
        a, b = jp.loc[(n, q)], j2.loc[(n, q)]
        T[f"edge{q}"].append([n, f(a.precision, 3), f(b.precision, 3), f(a.recall, 3), f(b.recall, 3), f(a.f1, 3), f(b.f1, 3), f(a.grad_mse, 0), f(b.grad_mse, 0)])
vd = df[df.method == "JPEG"].assign(r=lambda d: (d.bytes - d.real_jpeg_bytes) / d.real_jpeg_bytes * 100)
T["valid"] = [[str(q), f(vd[vd.q == q].r.mean(), 1), f(vd[vd.q == q].r.min(), 1), f(vd[vd.q == q].r.max(), 1)] for q in sorted(df.q.unique())]
T["valid_all"] = [f(vd.r.mean(), 1), f(vd.r.abs().max(), 1)]
# số liệu cho phần nhận xét
p = df.pivot_table(index=["image", "q"], columns="method", values=["psnr", "f1", "ssim", "grad_mse", "precision", "recall", "bytes"])
dp = p["psnr"]["JPEG2000"] - p["psnr"]["JPEG"]
facts = dict(n=len(dp), psnr_mean=float(dp.mean()), psnr_min=float(dp.min()), psnr_max=float(dp.max()),
             psnr_neg=[[i, int(q), float(v)] for (i, q), v in dp[dp < 0].items()],
             f1_neg=[[i, int(q), float(v)] for (i, q), v in (p["f1"]["JPEG2000"] - p["f1"]["JPEG"])[(p["f1"]["JPEG2000"] - p["f1"]["JPEG"]) < 0].items()],
             grad_worse=[[i, int(q)] for (i, q), v in (p["grad_mse"]["JPEG2000"] - p["grad_mse"]["JPEG"])[(p["grad_mse"]["JPEG2000"] - p["grad_mse"]["JPEG"]) > 0].items()],
             ssim_worse=[[i, int(q)] for (i, q), v in (p["ssim"]["JPEG2000"] - p["ssim"]["JPEG"])[(p["ssim"]["JPEG2000"] - p["ssim"]["JPEG"]) < 0].items()],
             prec_better=int(((p["precision"]["JPEG2000"] - p["precision"]["JPEG"]) > 0).sum()),
             recall_worse=int(((p["recall"]["JPEG2000"] - p["recall"]["JPEG"]) < 0).sum()),
             size_diff_max=float(((p["bytes"]["JPEG2000"] - p["bytes"]["JPEG"]) / p["bytes"]["JPEG"]).abs().max() * 100),
             size_diff_mean=float(((p["bytes"]["JPEG2000"] - p["bytes"]["JPEG"]) / p["bytes"]["JPEG"]).abs().mean() * 100),
             cam=list(map(int, pos_cam)), page=list(map(int, pos_page)))
T["facts"] = facts
json.dump(T, open("tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

with open("tables.json", "w", encoding="utf-8") as f_out:
    json.dump(T, f_out, ensure_ascii=False, indent=1)
print(json.dumps(facts, ensure_ascii=False, indent=1))
