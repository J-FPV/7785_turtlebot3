# train_sign_classifier.py
import os, csv, cv2, pickle
import numpy as np
from glob import glob
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

def load_labels(labels_path):
    m={}
    with open(labels_path, newline="") as f:
        for row in csv.reader(f):
            if not row: continue
            m[f"{row[0].strip()}.png"]=int(row[1].strip())
    return m

def center_crop(img, frac=0.75):
    h,w=img.shape[:2]; ch,cw=int(h*frac),int(w*frac)
    y0=(h-ch)//2; x0=(w-cw)//2
    return img[y0:y0+ch, x0:x0+cw]

def hsv_hist(img, bins=(8,8,8)):
    hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],None,bins,[0,180,0,256,0,256])
    return cv2.normalize(hist, None).flatten()

def sobel_mag_hist(img, bins=32):
    g=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx=cv2.Sobel(g, cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(g, cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gx,gy); mag=cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    h=cv2.calcHist([mag],[0],None,[bins],[0,256]).flatten()
    return h/(h.sum()+1e-6)

def extract_features(bgr):
    img=center_crop(bgr,0.75)
    img=cv2.resize(img,(128,128))
    return np.hstack([hsv_hist(img), sobel_mag_hist(img)]).astype(np.float32)

def load_dataset(img_dir, labels_path):
    labels=load_labels(labels_path)
    X,y=[],[]
    for p in glob(os.path.join(img_dir,"*.png")):
        fn=os.path.basename(p)
        if fn not in labels: continue
        img=cv2.imread(p, cv2.IMREAD_COLOR)
        X.append(extract_features(img)); y.append(labels[fn])
    return np.vstack(X), np.array(y)

if __name__=="__main__":
    import argparse, pickle
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--model_out", default="my_model.pkl")
    a=ap.parse_args()
    X,y=load_dataset(a.data_path, os.path.join(a.data_path,"labels.txt"))
    Xtr,Xva,ytr,yva=train_test_split(X,y,test_size=0.2,stratify=y,random_state=0)
    from sklearn.utils.class_weight import compute_class_weight
    cw=dict(enumerate(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)))
    pipe=Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        ("svc", SVC(C=16.0, kernel="rbf", gamma="scale", class_weight=cw))
    ])
    pipe.fit(Xtr,ytr)
    print("Val acc:", pipe.score(Xva,yva))
    with open(a.model_out,"wb") as f: pickle.dump({"model":pipe},f)
    print("Saved", a.model_out)
