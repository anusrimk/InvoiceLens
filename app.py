import streamlit as st
import pandas as pd, joblib
from pipeline import *
st.set_page_config(page_title='InvoiceLens',page_icon='📄',layout='wide')
A=ROOT/'artifacts'
st.caption('BANKING OPERATIONS / DOCUMENT INTELLIGENCE')
st.title('InvoiceLens')
st.write('Inspect scan quality. Extract text. Route documents with confidence.')
page=st.sidebar.radio('Workspace',['Overview','Scan laboratory','Model evaluation','Methodology & viva'])
ready=all((A/f).exists() for f in ['quality.joblib','routing.joblib','metrics.json'])
st.sidebar.caption('Models trained locally' if ready else 'Demo mode • run notebook to train models')
if page=='Overview':
    st.subheader('From unreliable scans to actionable queues')
    st.write('A bank receives faint, blurred and skewed documents. InvoiceLens identifies risky scans before OCR and routes acceptable documents using text features.')
    cols=st.columns(4)
    for c,(a,b) in zip(cols,[('01 · Ingest','Receipt image'),('02 · Inspect','Visual quality gate'),('03 · Extract','Enhanced OCR'),('04 · Route','TF-IDF classifier')]):
        with c.container(border=True):
            st.caption(a)
            st.markdown(f"**{b}**")
    st.info('SROIE is a retail receipt dataset. Quality labels are synthetic proxies; routing labels follow a demonstration keyword policy, not actual bank decisions.')
    st.write('Open Scan laboratory to upload a receipt, simulate degradation and compare processing stages. Model evaluation displays measured results after notebook training.')
elif page=='Scan laboratory':
    upload=st.file_uploader('Upload a receipt or invoice',type=['png','jpg','jpeg','tif','tiff','bmp'])
    samples=sorted(p for p in (ROOT/'data').rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff','.bmp'})
    chosen=st.selectbox('Or choose a dataset image', [None]+samples,format_func=lambda p: p.name if p else 'Select image')
    im=cv2.imdecode(np.frombuffer(upload.getvalue(),np.uint8),cv2.IMREAD_COLOR) if upload else cv2.imread(str(chosen)) if chosen else None
    if im is None: st.info('Choose a valid image to begin.'); st.stop()
    kind=st.radio('Scan condition',['original','blur','faint','skew'],horizontal=True)
    if kind!='original': im=degrade(im,kind)
    low,high=st.slider('Canny thresholds (visual experiment)',0,255,(50,150)); high=max(low+1,high)
    imgs=stages(im,low,high)
    for offset in [0,3]:
        for c,img,name in zip(st.columns(3),imgs[offset:offset+3],['Original RGB','Grayscale','CLAHE enhancement','Gaussian filter','Canny edges','Contour overlay'][offset:offset+3]):
            c.image(img,channels='BGR' if img.ndim==3 else 'RGB',caption=name,use_container_width=True)
    st.caption('HSV channel means: '+str(np.round(cv2.cvtColor(imgs[0],cv2.COLOR_BGR2HSV).mean(axis=(0,1)),2)))
    f=features(im,CFG['canny_low'],CFG['canny_high']); st.dataframe(pd.DataFrame({'Feature':FEATURES,'Value':f}),hide_index=True,use_container_width=True)
    if ready:
        q=joblib.load(A/'quality.joblib'); frame=pd.DataFrame([f],columns=FEATURES); score=float(q.predict_proba(frame)[0,0]); reject=bool(q.predict(frame)[0]); st.metric('Model acceptance probability',f'{score:.1%}')
    else:
        reject=f[0]<35 or f[1]<15 or f[-1]>8; st.caption('Untrained demo gate: illustrative sharpness, contrast and skew thresholds; no calibrated probability.')
    if reject: st.error('Quality gate: REVIEW / RESCAN')
    else: st.success('Quality gate: ACCEPT')
    override=st.checkbox('Allow OCR for rejected scans (diagnostic only)')
    if st.button('Extract text and route',disabled=reject and not override,type='primary'):
        try:
            with st.spinner('Extracting text…'): t=ocr(im)
            st.text_area('OCR output',t,height=230)
            if not t.strip(): st.warning('No readable text; manual review required.')
            elif reject: st.warning('Diagnostic only — rejected document is not routed.')
            elif ready:
                r=joblib.load(A/'routing.joblib'); st.success('Suggested queue: '+str(r.predict([t])[0])); st.dataframe(pd.DataFrame({'Queue':r.classes_,'Probability':r.predict_proba([t])[0]}),hide_index=True)
            else: st.success('Rule-based demo queue: '+route_label(t))
        except Exception as e: st.error(f'OCR failed: {e}. Verify Tesseract installation.')
elif page=='Model evaluation':
    if not ready: st.warning('Run all notebook cells to generate actual metrics. No results are fabricated.')
    else:
        m=json.loads((A/'metrics.json').read_text()); cols=st.columns(3)
        for c,k in zip(cols,['routing_accuracy','quality_precision','quality_recall']): c.metric(k.replace('_',' ').title(),f'{m[k]:.1%}')
        st.write('Positive quality class = reject. Routing accuracy measures agreement with proxy queue labels.'); st.json(m)
        for f,title in [('routing_comparison.csv','Vocabulary and model comparison'),('thresholds.csv','Canny threshold experiment')]:
            if (A/f).exists():
                st.subheader(title)
                try: st.dataframe(pd.read_csv(A/f),use_container_width=True)
                except pd.errors.EmptyDataError: st.info('No valid comparison available.')
else:
    st.subheader('Methodology and viva guide')
    for title,body in [('Why grayscale?','Intensity captures document structure without unnecessary colour channels. HSV separates illumination from colour.'),('Why CLAHE and Gaussian?','CLAHE improves local contrast; Gaussian filtering reduces high-frequency noise but may erase fine strokes.'),('Why Canny and contours?','Edges and connected boundaries quantify structure. Low thresholds retain faint edges and noise; high thresholds suppress both.'),('Why TF-IDF?','Counts are weighted by inverse document frequency. Bigrams capture phrases; min_df and max_df prune rare and ubiquitous tokens.'),('Why split before augmentation?','Variants of the same receipt must stay together to prevent leakage.'),('Limitations and deployment','Synthetic quality labels, proxy queues, OCR errors and retail-to-bank domain shift. Secure storage, Tesseract, human review and monitoring are needed.'),('Future scope','Real bank labels, deskew, calibrated rejection thresholds and drift monitoring.')]:
        with st.expander(title,expanded=True): st.write(body)
