"""Thực nghiệm so sánh JPEG (mô phỏng) và JPEG2000 trên bộ 6 ảnh xám.
Kết quả: ket_qua_tong_hop.csv, khoi_minh_hoa.json, thư mục recon/ (ảnh tái tạo)."""
import os, json, io
from multiprocessing import Pool
import numpy as np, cv2
from skimage import data
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import jpeg_jp2_project as P

QS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]


def get_images():
    return {
        "camera": data.camera(),
        "astronaut": cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY),
        "moon": data.moon(),
        "coins": data.coins(),
        "page": data.page(),
        "brick": data.brick(),
    }


def run_one(args):
    name, q = args
    img = get_images()[name]
    raw = img.size
    rec, nbytes, info = P.jpeg_simulate(img, q)
    real = P.real_jpeg(img, q)
    ratio = raw / nbytes
    dec2k, b2k = P.jp2_encode(img, ratio)
    rows = []
    for method, r, nb in (("JPEG", rec, nbytes), ("JPEG2000", dec2k, b2k)):
        em = P.edge_metrics(img, r)
        rows.append(dict(image=name, q=q, method=method, raw=raw, bytes=nb, cr=raw / nb,
                         bpp=8 * nb / raw, mse=P.mse(img, r), psnr=P.psnr(img, r),
                         ssim=float(ssim(img, r, data_range=255)), real_jpeg_bytes=real,
                         nonzero=info["nonzero"], blocks=info["blocks"], **em))
        if q in (10, 50, 90):
            cv2.imwrite(f"recon/{name}_{q}_{method}.png", r)
    return rows


def block_example(img):
    """Chọn một khối 8x8 có chi tiết vừa phải và ghi lại từng bước."""
    h, w = img.shape
    cands = []
    for y in range(0, h - 7, 8):
        for x in range(0, w - 7, 8):
            cands.append((img[y:y+8, x:x+8].astype(float).std(), y, x))
    cands.sort()
    _, y, x = cands[int(len(cands) * 0.8)]
    blk = img[y:y+8, x:x+8].astype(np.float64)
    Q = P.quant_table(50)
    coef = P.C8 @ (blk - 128) @ P.C8.T
    qc = np.round(coef / Q).astype(int)
    zz = [int(qc[i, j]) for i, j in P.ZZ]
    pairs, run = [], 0
    last = max((i for i in range(1, 64) if zz[i] != 0), default=0)
    for i in range(1, last + 1):
        if zz[i] == 0:
            run += 1
        else:
            pairs.append([run, zz[i], P.category(zz[i])]); run = 0
    rec = P.C8.T @ (qc * Q) @ P.C8 + 128
    return dict(pos=[int(y), int(x)], pixels=blk.astype(int).tolist(), dct=np.round(coef).astype(int).tolist(),
                q50=Q.astype(int).tolist(), quant=qc.tolist(), zigzag=zz, pairs=pairs,
                rec=np.clip(np.round(rec), 0, 255).astype(int).tolist(),
                dc=zz[0], dc_size=P.category(zz[0]))


if __name__ == "__main__":
    import pandas as pd
    os.makedirs("recon", exist_ok=True)
    imgs = get_images()
    jobs = [(n, q) for n in imgs for q in QS]
    with Pool(os.cpu_count()) as pool:
        out = pool.map(run_one, jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv("ket_qua_tong_hop.csv", index=False, encoding="utf-8-sig")
    json.dump(block_example(imgs["camera"]), open("khoi_minh_hoa.json", "w"))
    # Kiểm tra TC1: DCT-IDCT không lượng tử và Q=100
    img = imgs["camera"]
    blk = img[96:104, 160:168].astype(float) - 128
    err = np.abs(P.C8.T @ (P.C8 @ blk @ P.C8.T) @ P.C8 - blk).max()
    rec100, nb100, _ = P.jpeg_simulate(img, 100)
    tc1 = dict(dct_idct_max_err=float(err), q100_psnr=P.psnr(img, rec100), q100_mse=P.mse(img, rec100),
               q100_bytes=nb100, orth=float(np.abs(P.C8 @ P.C8.T - np.eye(8)).max()))
    json.dump(tc1, open("tc1.json", "w"))
    print(df.groupby("method")[["cr", "mse", "psnr", "ssim", "f1"]].mean())
    print(tc1)
