"""
Đề tài: Nén ảnh JPEG và khảo sát JPEG2000
 1. Mô phỏng JPEG (ảnh xám): chia khối 8x8 -> DCT -> lượng tử hóa -> zigzag
    -> DPCM (DC) + RLE (AC) -> mã hóa Huffman (tính số bit) -> giải mã -> ảnh tái tạo
 2. Thử nghiệm JPEG2000 bằng Pillow (OpenJPEG)
 3. So sánh dung lượng, tỉ số nén, MSE, PSNR và ảnh hưởng đến đường biên (Canny/Sobel)

Chạy:  python jpeg_jp2_project.py [duong_dan_anh]
Thư viện: numpy, opencv-python, pillow, matplotlib
"""
import sys, os, io, heapq, itertools
from collections import Counter
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "ket_qua"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. JPEG
Q_LUM = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)


def dct_matrix(n=8):
    """Ma trận DCT-II trực chuẩn: C @ X @ C.T"""
    C = np.zeros((n, n))
    for k in range(n):
        for i in range(n):
            a = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
            C[k, i] = a * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    return C


C8 = dct_matrix()


def zigzag_order(n=8):
    idx = sorted(((i, j) for i in range(n) for j in range(n)),
                 key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 == 0 else p[0]))
    return idx


ZZ = zigzag_order()


def quant_table(quality):
    """Công thức chuẩn IJG: quality 1..100 -> bảng lượng tử."""
    quality = min(max(quality, 1), 100)
    s = 5000 / quality if quality < 50 else 200 - 2 * quality
    q = np.floor((Q_LUM * s + 50) / 100)
    return np.clip(q, 1, 255)


def category(v):
    """Số bit cần để biểu diễn |v| (SIZE trong JPEG)."""
    return int(abs(int(v))).bit_length()


def huffman_lengths(freq):
    """Trả về dict symbol -> độ dài mã Huffman."""
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    cnt = itertools.count()
    heap = [(f, next(cnt), {s: 0}) for s, f in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        f1, _, d1 = heapq.heappop(heap)
        f2, _, d2 = heapq.heappop(heap)
        merged = {s: l + 1 for s, l in d1.items()}
        merged.update({s: l + 1 for s, l in d2.items()})
        heapq.heappush(heap, (f1 + f2, next(cnt), merged))
    return heap[0][2]


def encode_block_symbols(zz, prev_dc):
    """DPCM cho DC, RLE (run,size) cho AC. Trả về (dc_sym, ac_syms, extra_bits)."""
    diff = int(zz[0]) - prev_dc
    dc_size = category(diff)
    extra = dc_size
    ac = []
    run = 0
    last_nz = max((i for i in range(1, 64) if zz[i] != 0), default=0)
    for i in range(1, last_nz + 1):
        v = int(zz[i])
        if v == 0:
            run += 1
            if run == 16:           # ZRL
                ac.append((15, 0))
                run = 0
        else:
            s = category(v)
            ac.append((run, s))
            extra += s
            run = 0
    if last_nz < 63:
        ac.append((0, 0))           # EOB
    return dc_size, ac, extra


def jpeg_simulate(img, quality):
    """Mô phỏng nén JPEG. Trả về (ảnh tái tạo, số byte ước tính, thông tin phụ)."""
    h, w = img.shape
    H, W = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    pad = np.pad(img.astype(np.float64), ((0, H - h), (0, W - w)), mode="edge") - 128
    Q = quant_table(quality)

    rec = np.zeros_like(pad)
    dc_freq, ac_freq = Counter(), Counter()
    extra_total, prev_dc, all_blocks = 0, 0, []
    nz_count = 0

    for y in range(0, H, 8):
        for x in range(0, W, 8):
            blk = pad[y:y + 8, x:x + 8]
            coef = C8 @ blk @ C8.T                  # DCT
            qc = np.round(coef / Q).astype(np.int32)  # Lượng tử hóa
            zz = np.array([qc[i, j] for i, j in ZZ])
            nz_count += np.count_nonzero(qc)
            dc_sym, ac_syms, extra = encode_block_symbols(zz, prev_dc)
            prev_dc = int(zz[0])
            dc_freq[dc_sym] += 1
            ac_freq.update(ac_syms)
            extra_total += extra
            # Giải mã: giải lượng tử + IDCT
            rec[y:y + 8, x:x + 8] = C8.T @ (qc * Q) @ C8

    dc_len = huffman_lengths(dc_freq)
    ac_len = huffman_lengths(ac_freq)
    bits = (sum(dc_len[s] * f for s, f in dc_freq.items())
            + sum(ac_len[s] * f for s, f in ac_freq.items())
            + extra_total)
    nbytes = int(np.ceil(bits / 8)) + 600          # ~600 byte header/bảng (xấp xỉ)
    out = np.clip(np.round(rec + 128), 0, 255).astype(np.uint8)[:h, :w]
    return out, nbytes, {"nonzero": nz_count, "blocks": (H // 8) * (W // 8)}


# ------------------------------------------------------------- 2. JPEG2000
def jp2_encode(img, ratio):
    """Nén JPEG2000 với tỉ số nén mong muốn. Trả về (ảnh giải mã, số byte)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG2000", quality_mode="rates",
                              quality_layers=[ratio], irreversible=True)
    data = buf.getvalue()
    dec = np.array(Image.open(io.BytesIO(data)).convert("L"))
    return dec, len(data)


def real_jpeg(img, quality):
    """JPEG thật của Pillow, để đối chiếu kích thước với mô phỏng."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, optimize=True)
    return len(buf.getvalue())


# ------------------------------------------------------------- 3. Đánh giá
def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    m = mse(a, b)
    return float("inf") if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def canny(img):
    return cv2.Canny(img, 100, 200) > 0


def sobel_mag(img):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def edge_metrics(orig, rec):
    """So sánh đường biên: precision/recall/F1 (Canny) và MSE gradient (Sobel)."""
    e0, e1 = canny(orig), canny(rec)
    # cho phép lệch 1 pixel
    k = np.ones((3, 3), np.uint8)
    d0 = cv2.dilate(e0.astype(np.uint8), k) > 0
    d1 = cv2.dilate(e1.astype(np.uint8), k) > 0
    tp_p = np.logical_and(e1, d0).sum()
    tp_r = np.logical_and(e0, d1).sum()
    prec = tp_p / max(e1.sum(), 1)
    rec_ = tp_r / max(e0.sum(), 1)
    f1 = 2 * prec * rec_ / max(prec + rec_, 1e-12)
    g_mse = float(np.mean((sobel_mag(orig) - sobel_mag(rec)) ** 2))
    return dict(edges_orig=int(e0.sum()), edges_rec=int(e1.sum()),
                precision=prec, recall=rec_, f1=f1, grad_mse=g_mse)


def load_image(path):
    if path and os.path.exists(path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        from skimage import data
        img = data.camera()
        print("Không có ảnh đầu vào -> dùng ảnh mẫu 'cameraman'")
    return img


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    img = load_image(path)
    h, w = img.shape
    raw = h * w
    cv2.imwrite(f"{OUT}/anh_goc.png", img)
    print(f"Ảnh {w}x{h}, dung lượng thô = {raw} byte\n")

    qualities = [10, 20, 30, 50, 70, 90]
    rows = []
    store = {}
    hdr = (f"{'Q':>3} | {'Phương pháp':<10} | {'Byte':>8} | {'CR':>6} | {'bpp':>5} | "
           f"{'MSE':>8} | {'PSNR':>7} | {'F1 biên':>7} | {'MSE grad':>9}")
    print(hdr)
    print("-" * len(hdr))
    for q in qualities:
        rec, nbytes, info = jpeg_simulate(img, q)
        ref_bytes = real_jpeg(img, q)
        # JPEG2000 với CÙNG tỉ số nén như JPEG mô phỏng -> so sánh công bằng
        ratio = raw / nbytes
        dec2k, b2k = jp2_encode(img, ratio)
        for name, r, nb in (("JPEG", rec, nbytes), ("JPEG2000", dec2k, b2k)):
            em = edge_metrics(img, r)
            row = dict(q=q, method=name, bytes=nb, cr=raw / nb, bpp=8 * nb / raw,
                       mse=mse(img, r), psnr=psnr(img, r), **em)
            rows.append(row)
            print(f"{q:>3} | {name:<10} | {nb:>8} | {row['cr']:>6.2f} | {row['bpp']:>5.2f} | "
                  f"{row['mse']:>8.2f} | {row['psnr']:>7.2f} | {em['f1']:>7.3f} | {em['grad_mse']:>9.1f}")
        store[q] = (rec, dec2k)
        print(f"    (JPEG thật của Pillow Q={q}: {ref_bytes} byte - để đối chiếu)")

    # ---- Biểu đồ rate-distortion
    plt.figure(figsize=(6, 4))
    for m, mk in (("JPEG", "o-"), ("JPEG2000", "s-")):
        xs = [r["bpp"] for r in rows if r["method"] == m]
        ys = [r["psnr"] for r in rows if r["method"] == m]
        plt.plot(xs, ys, mk, label=m)
    plt.xlabel("bpp"); plt.ylabel("PSNR (dB)"); plt.grid(alpha=.3); plt.legend()
    plt.title("PSNR theo bitrate"); plt.tight_layout()
    plt.savefig(f"{OUT}/rate_distortion.png", dpi=150); plt.close()

    # ---- So sánh hình ảnh + đường biên ở mức nén mạnh (Q=10)
    q = 10
    rec, dec2k = store[q]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for a, (t, im) in zip(ax[0], (("Ảnh gốc", img), (f"JPEG Q={q}", rec), ("JPEG2000 cùng CR", dec2k))):
        a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
    for a, (t, im) in zip(ax[1], (("Canny gốc", img), ("Canny JPEG", rec), ("Canny JPEG2000", dec2k))):
        a.imshow(canny(im), cmap="gray"); a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/so_sanh_bien.png", dpi=130); plt.close()

    # ---- Ảnh sai khác (khuếch đại)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, (t, im) in zip(ax, ((f"|Gốc - JPEG| Q={q}", rec), ("|Gốc - JPEG2000|", dec2k))):
        a.imshow(np.abs(img.astype(int) - im.astype(int)), cmap="hot", vmin=0, vmax=40)
        a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/sai_khac.png", dpi=130); plt.close()

    # ---- Xuất CSV
    import csv
    with open(f"{OUT}/bang_so_sanh.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    print(f"\nĐã lưu kết quả vào thư mục '{OUT}/'")


if __name__ == "__main__":
    main()
