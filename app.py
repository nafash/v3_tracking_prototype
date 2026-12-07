import io, json, math, os, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone
import cv2, numpy as np, pandas as pd, streamlit as st, torch
import torch.nn.functional as F
from ultralytics import YOLO

st.set_page_config(page_title='Etapa 3 — duas câmeras', layout='wide')
st.title('Etapa 3 — Rastreamento entre duas câmeras')
st.warning('Protótipo experimental. Similaridade visual e compatibilidade temporal geram hipóteses de associação; não comprovam identidade.')

@st.cache_resource
def load_osnet():
    import torchreid
    m = torchreid.models.build_model(name='osnet_x0_25', num_classes=1000, loss='softmax', pretrained=True)
    m.eval(); return m

def crop_tensor(frame, box):
    h,w=frame.shape[:2]; x1,y1,x2,y2=map(int,box)
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
    if x2<=x1 or y2<=y1: return None
    im=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB)
    im=cv2.resize(im,(128,256)).astype(np.float32)/255
    im=(im-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    return torch.from_numpy(im.transpose(2,0,1)).float().unsqueeze(0)

def unit(v):
    n=np.linalg.norm(v); return v/n if n>1e-12 else v

def process_camera(data, cam, detector, reid, conf, sample_n, offset, progress):
    f=tempfile.NamedTemporaryFile(suffix='.mp4',delete=False); f.write(data); f.close()
    cap=cv2.VideoCapture(f.name)
    if not cap.isOpened(): raise RuntimeError(f'Não foi possível abrir o vídeo da câmera {cam}.')
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.; total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rows=[]; feats={}; samples={}; idx=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            r=detector.track(frame,persist=True,classes=[0],conf=conf,tracker='bytetrack.yaml',verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                boxes=r.boxes.xyxy.cpu().numpy(); ids=r.boxes.id.cpu().numpy().astype(int); cs=r.boxes.conf.cpu().numpy()
                for box,lid,c in zip(boxes,ids,cs):
                    rows.append(dict(camera=cam,frame=idx,time_s=float(offset+idx/fps),local_id=int(lid),confidence=float(c),x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3])))
                    if idx%sample_n==0 and samples.get(int(lid),0)<30:
                        x=crop_tensor(frame,box)
                        if x is not None:
                            with torch.no_grad(): v=F.normalize(reid(x),p=2,dim=1).squeeze(0).cpu().numpy()
                            feats.setdefault(int(lid),[]).append(v); samples[int(lid)]=samples.get(int(lid),0)+1
            idx+=1
            if total and idx%20==0: progress(min(idx/total,1.))
    finally:
        cap.release(); os.unlink(f.name)
    progress(1.)
    df=pd.DataFrame(rows)
    if df.empty: raise RuntimeError(f'Nenhuma pessoa rastreada na câmera {cam}.')
    tracks=[]
    for lid,g in df.groupby('local_id'):
        vs=feats.get(int(lid),[]); emb=unit(np.mean(np.stack(vs),axis=0)) if vs else None
        tracks.append(dict(camera=cam,local_id=int(lid),first_frame=int(g.frame.min()),last_frame=int(g.frame.max()),start_time_s=float(g.time_s.min()),end_time_s=float(g.time_s.max()),detections=len(g),embedding=emb))
    return df,tracks,float(fps),idx

def associate(ta,tb,min_gap,max_gap,threshold,both):
    dirs=[('A','B',ta,tb)]
    if both: dirs.append(('B','A',tb,ta))
    cand=[]
    for sc,dc,srcs,dsts in dirs:
        for s in srcs:
            for d in dsts:
                if s['embedding'] is None or d['embedding'] is None: continue
                gap=d['start_time_s']-s['end_time_s']; sim=float(np.dot(s['embedding'],d['embedding']))
                if min_gap<=gap<=max_gap and sim>=threshold:
                    cand.append(dict(src_camera=sc,src_local_id=s['local_id'],dst_camera=dc,dst_local_id=d['local_id'],transition_s=gap,cosine_similarity=sim,decision='candidata'))
    cand.sort(key=lambda x:x['cosine_similarity'],reverse=True)
    used=set(); accepted=[]
    for c in cand:
        a=(c['src_camera'],c['src_local_id']); b=(c['dst_camera'],c['dst_local_id'])
        if a in used or b in used: continue
        used.update([a,b]); accepted.append(c)
    accepted_keys={(x['src_camera'],x['src_local_id'],x['dst_camera'],x['dst_local_id']) for x in accepted}
    for c in cand:
        k=(c['src_camera'],c['src_local_id'],c['dst_camera'],c['dst_local_id'])
        c['decision']='aceita' if k in accepted_keys else 'conflito_um_para_um'
    return cand,accepted

def build_tables(da,db,ta,tb,candidates,accepted):
    tracks=ta+tb; linked={};
    for c in accepted:
        linked[(c['src_camera'],c['src_local_id'])]=(c['dst_camera'],c['dst_local_id'])
        linked[(c['dst_camera'],c['dst_local_id'])]=(c['src_camera'],c['src_local_id'])
    # cada tracklet participa de no máximo um par; IDs globais por par ou tracklet isolado
    gids={}; n=0
    for t in tracks:
        k=(t['camera'],t['local_id'])
        if k in gids: continue
        n+=1; gids[k]=n
        other=linked.get(k)
        if other is not None: gids[other]=n
    trows=[{k:v for k,v in t.items() if k!='embedding'}|{'global_id':gids[(t['camera'],t['local_id'])]} for t in tracks]
    det=pd.concat([da,db],ignore_index=True)
    det['global_id']=[gids[(r.camera,int(r.local_id))] for r in det.itertuples()]
    return det,pd.DataFrame(trows),pd.DataFrame(candidates)

def render_video(data,det,cam):
    f=tempfile.NamedTemporaryFile(suffix='.mp4',delete=False); f.write(data); f.close()
    cap=cv2.VideoCapture(f.name); fps=cap.get(cv2.CAP_PROP_FPS) or 30.; w=int(cap.get(3)); h=int(cap.get(4))
    out=tempfile.NamedTemporaryFile(suffix='.mp4',delete=False).name
    writer=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    groups={int(k):g for k,g in det[det.camera==cam].groupby('frame')}; idx=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        for r in groups.get(idx,[]).itertuples():
            x1,y1,x2,y2=map(int,[r.x1,r.y1,r.x2,r.y2]); label=f'G{r.global_id} | {cam}:{r.local_id}'
            cv2.rectangle(frame,(x1,y1),(x2,y2),(50,220,50),2); cv2.putText(frame,label,(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(50,220,50),2)
        writer.write(frame); idx+=1
    cap.release(); writer.release(); data_out=Path(out).read_bytes(); os.unlink(f.name); os.unlink(out); return data_out

with st.sidebar:
    st.header('Parâmetros')
    model_name=st.text_input('Modelo YOLO','yolov8n.pt')
    confidence=st.slider('Confiança YOLO',.1,.9,.35,.05)
    threshold=st.slider('Similaridade mínima OSNet',.3,.95,.70,.01)
    min_gap=st.number_input('Transição mínima (s)',0.,3600.,3.,1.)
    max_gap=st.number_input('Transição máxima (s)',1.,7200.,90.,1.)
    both=st.checkbox('Permitir A→B e B→A',True)
    sample_n=st.number_input('Embedding a cada N frames',1,120,10,1)

c1,c2=st.columns(2)
with c1:
    st.subheader('Câmera A'); file_a=st.file_uploader('Vídeo A',type=['mp4','avi','mov','mkv'],key='a')
    offset_a=st.number_input('Deslocamento temporal A (s)',value=0.,step=.1)
with c2:
    st.subheader('Câmera B'); file_b=st.file_uploader('Vídeo B',type=['mp4','avi','mov','mkv'],key='b')
    offset_b=st.number_input('Deslocamento temporal B (s)',value=0.,step=.1)
st.info('Tempo usado = deslocamento informado + quadro/FPS. Se ambos os arquivos começam no mesmo instante, deixe os dois deslocamentos em zero. Se B começa 12 s depois de A, use A=0 e B=12. Os deslocamentos devem compartilhar a mesma referência temporal.')

if st.button('Analisar as duas câmeras',type='primary',disabled=not(file_a and file_b)):
    if max_gap<=min_gap: st.error('A transição máxima precisa ser maior que a mínima.')
    else:
        try:
            with st.spinner('Carregando YOLO e OSNet...'):
                reid=load_osnet()
            pa=st.progress(0.,text='Processando câmera A')
            da,ta,fpsa,na=process_camera(file_a.getvalue(),'A',YOLO(model_name),reid,confidence,int(sample_n),offset_a,pa.progress)
            pb=st.progress(0.,text='Processando câmera B')
            db,tb,fpsb,nb=process_camera(file_b.getvalue(),'B',YOLO(model_name),reid,confidence,int(sample_n),offset_b,pb.progress)
            candidates,accepted=associate(ta,tb,min_gap,max_gap,threshold,both)
            det,track_df,assoc_df=build_tables(da,db,ta,tb,candidates,accepted)
            with st.spinner('Gerando vídeos anotados...'):
                va=render_video(file_a.getvalue(),det,'A'); vb=render_video(file_b.getvalue(),det,'B')
            report={'project':'Etapa 3 — duas câmeras','created_at_utc':datetime.now(timezone.utc).isoformat(),'camera_A':{'filename':file_a.name,'fps':fpsa,'frames':na,'offset_s':offset_a},'camera_B':{'filename':file_b.name,'fps':fpsb,'frames':nb,'offset_s':offset_b},'parameters':{'min_transition_s':min_gap,'max_transition_s':max_gap,'osnet_cosine_threshold':threshold,'both_directions':both,'yolo_model':model_name},'summary':{'detections':len(det),'tracklets':len(track_df),'global_ids':int(det.global_id.nunique()),'candidate_associations':len(candidates),'accepted_associations':len(accepted)},'limitations':['Extremos de tracklets aproximam entrada/saída do campo de visão.','Não há zonas ROI de entrada/saída nesta versão.','Associação gulosa um-para-um; não é otimização global.','Não calcula IDF1/MOTA sem ground truth.','Similaridade visual não comprova identidade.','A rota física é representada apenas pela direção e janela temporal; geometria da rota ainda não é modelada.']}
            artifacts={'camera_A_anotada.mp4':va,'camera_B_anotada.mp4':vb,'deteccoes.csv':det.to_csv(index=False).encode('utf-8-sig'),'trajetorias.csv':track_df.to_csv(index=False).encode('utf-8-sig'),'associacoes.csv':assoc_df.to_csv(index=False).encode('utf-8-sig'),'relatorio.json':json.dumps(report,ensure_ascii=False,indent=2).encode()}
            zbuf=io.BytesIO()
            with zipfile.ZipFile(zbuf,'w',zipfile.ZIP_DEFLATED) as z:
                for name,content in artifacts.items(): z.writestr(name,content)
            artifacts['resultados_completos.zip']=zbuf.getvalue()
            st.session_state['e3_artifacts']=artifacts; st.session_state['e3_report']=report; st.session_state['e3_tracks']=track_df; st.session_state['e3_assoc']=assoc_df
            st.success('Análise concluída. Os arquivos podem ser baixados sem reprocessar o vídeo nesta sessão.')
        except Exception as e: st.exception(e)

if 'e3_report' in st.session_state:
    st.divider(); st.subheader('Resumo')
    s=st.session_state['e3_report']['summary']; cols=st.columns(4)
    for col,label,key in zip(cols,['Detecções','Trajetórias locais','IDs globais','Associações aceitas'],['detections','tracklets','global_ids','accepted_associations']): col.metric(label,s[key])
    st.subheader('Trajetórias'); st.dataframe(st.session_state['e3_tracks'],use_container_width=True)
    st.subheader('Associações candidatas'); st.dataframe(st.session_state['e3_assoc'],use_container_width=True)
    st.subheader('Downloads')
    for name,data in st.session_state['e3_artifacts'].items():
        mime='application/zip' if name.endswith('.zip') else ('video/mp4' if name.endswith('.mp4') else ('application/json' if name.endswith('.json') else 'text/csv'))
        st.download_button(f'Baixar {name}',data=data,file_name=name,mime=mime,key='dl_'+name)
