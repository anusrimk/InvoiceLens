import cv2, numpy as np, pytesseract, re, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
FEATURES=['sharpness','contrast','brightness','edge_density','contours','skew']
def normalize(img):
    h,w=img.shape[:2]; s=min(1,1000/max(h,w)); return cv2.resize(img,None,fx=s,fy=s) if s<1 else img.copy()
def stages(img,low=50,high=150):
    img=normalize(img); gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    enhanced=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(gray)
    filtered=cv2.GaussianBlur(enhanced,(3,3),0)
    edges=cv2.Canny(filtered,low,high)
    contours,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    overlay=img.copy(); cv2.drawContours(overlay,[c for c in contours if cv2.contourArea(c)>8],-1,(0,180,0),1)
    return img,gray,enhanced,filtered,edges,overlay

def features(img,low=50,high=150):
    _,g,_,_,e,_=stages(img,low,high)
    contours,_=cv2.findContours(e,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lines=cv2.HoughLinesP(e,1,np.pi/180,40,minLineLength=30,maxLineGap=10)
    angles=[]
    if lines is not None:
        for x,y,a,b in np.asarray(lines).reshape(-1, 4):
            angle=np.degrees(np.arctan2(b-y,a-x)); angle=(angle+90)%180-90
            if abs(angle)<35: angles.append(angle)
    return [float(cv2.Laplacian(g,cv2.CV_64F).var()),float(g.std()),float(g.mean()),float((e>0).mean()),float(sum(cv2.contourArea(c)>8 for c in contours)),float(abs(np.median(angles))) if angles else 0.]
def degrade(img,kind):
    img=normalize(img)
    if kind=='blur': return cv2.GaussianBlur(img,(19,19),6)
    if kind=='faint': return cv2.addWeighted(img,.22,np.full_like(img,245),.78,0)
    h,w=img.shape[:2]; return cv2.warpAffine(img,cv2.getRotationMatrix2D((w/2,h/2),15,1),(w,h),borderValue=(255,255,255))
def ocr(img):
    g=stages(img)[2]; return pytesseract.image_to_string(g,config='--psm 6',timeout=CFG['ocr_timeout'])
def route_label(text):
    # Proxy policy, not human-annotated bank queue ground truth.
    if re.search(r'\b(tax|gst|vat|sst)\b',text,re.I): return 'Tax review'
    if re.search(r'\b(card|visa|mastercard|credit|debit)\b',text,re.I): return 'Card reconciliation'
    return 'General payments'
def reference_text(path):
    # SROIE polygon annotation: eight coordinates followed by transcription.
    for p in [path.with_suffix('.txt'),path.parent.parent/'box'/ (path.stem+'.txt'),path.parent.parent/'annotations'/(path.stem+'.txt')]:
        if p.exists():
            lines=p.read_text(errors='replace').splitlines(); out=[]
            for line in lines:
                parts=line.split(',',8)
                if len(parts)==9 and all(re.fullmatch(r'-?\d+',x.strip()) for x in parts[:8]): out.append(parts[8])
            if out: return '\n'.join(out)
    return None
