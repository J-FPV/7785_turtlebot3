# augment_offline.py
import os, csv, cv2, random
from glob import glob
from pathlib import Path
import numpy as np

def _rand(a, b):
    return a + (b - a) * random.random()

def jitter_hsv(bgr, h_deg=5, s=0.2, v=0.2):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[...,0] = (hsv[...,0] + _rand(-h_deg, h_deg)) % 180.0
    hsv[...,1] = np.clip(hsv[...,1] * (1.0 + _rand(-s, s)), 0, 255)
    hsv[...,2] = np.clip(hsv[...,2] * (1.0 + _rand(-v, v)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def rand_affine(bgr, rot_deg=10, scale_range=(0.9,1.1), trans_frac=0.08, perspective=0.0):
    h, w = bgr.shape[:2]
    # rotation + scale
    ang = _rand(-rot_deg, rot_deg)
    sc  = _rand(scale_range[0], scale_range[1])
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, sc)
    # translation
    tx = _rand(-trans_frac, trans_frac) * w
    ty = _rand(-trans_frac, trans_frac) * h
    M[:,2] += (tx, ty)
    out = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    # mild perspective (optional)
    if perspective > 0.0:
        dx = perspective * w; dy = perspective * h
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([[ _rand(-dx,dx), _rand(-dy,dy)],
                          [w+_rand(-dx,dx), _rand(-dy,dy)],
                          [w+_rand(-dx,dx), h+_rand(-dy,dy)],
                          [_rand(-dx,dx),   h+_rand(-dy,dy)]])
        P = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, P, (w,h), borderMode=cv2.BORDER_REFLECT101)
    return out

def rand_blur_noise(bgr, max_sigma=1.2, noise_std=10.0, p_blur=0.5, p_noise=0.5):
    out = bgr
    if random.random() < p_blur:
        k = random.choice([3,5])  # small blur
        out = cv2.GaussianBlur(out, (k,k), _rand(0.0, max_sigma))
    if random.random() < p_noise:
        n = np.random.normal(0, noise_std, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return out

def rand_cutout(bgr, max_frac=0.12, p=0.5):
    if random.random() >= p: return bgr
    h,w = bgr.shape[:2]
    ch = int(h * _rand(max_frac*0.5, max_frac))
    cw = int(w * _rand(max_frac*0.5, max_frac))
    y0 = random.randint(0, h - ch)
    x0 = random.randint(0, w - cw)
    out = bgr.copy()
    out[y0:y0+ch, x0:x0+cw] = int(np.mean(out))  # gray patch
    return out

def augment(bgr):
    img = bgr
    img = rand_affine(img, rot_deg=10, scale_range=(0.92,1.08), trans_frac=0.06, perspective=0.02)
    img = jitter_hsv(img, h_deg=5, s=0.18, v=0.22)
    img = rand_blur_noise(img, max_sigma=1.0, noise_std=8.0, p_blur=0.35, p_noise=0.4)
    img = rand_cutout(img, max_frac=0.12, p=0.35)
    return img

SRC = Path("./2025S_imgs")
DST = Path("./2025S_aug")
DST.mkdir(exist_ok=True, parents=True)

# copy original labels
with open(SRC/"labels.txt") as f:
    lines = [l.strip().split(",") for l in f if l.strip()]

with open(DST/"labels.txt","w", newline="") as out:
    for imgid, lab in lines:
        # original
        src_img = SRC / f"{imgid}.png"
        dst_img = DST / f"{imgid}.png"
        cv2.imwrite(str(dst_img), cv2.imread(str(src_img)))
        out.write(f"{imgid}, {lab}\n")
        # N augmented copies
        N = 3
        for k in range(N):
            img = cv2.imread(str(src_img))
            aug = augment(img)
            new_id = f"{imgid}_aug{k}"
            cv2.imwrite(str(DST/f"{new_id}.png"), aug)
            out.write(f"{new_id}, {lab}\n")
