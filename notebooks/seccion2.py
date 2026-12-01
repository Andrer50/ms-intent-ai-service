# APF3 Grupo 2 - Seccion 2: Correccion del modelo base (2a) y mejora/reentrenamiento (2b)
import re, os, json, time, unicodedata, joblib, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, make_scorer, classification_report
RS=42; np.random.seed(RS); CL=['consulta','intencion_compra','spam']
BASE_DIR=Path(__file__).resolve().parent
REPO_DIR=BASE_DIR.parent
DATA_CANDIDATES=[REPO_DIR/'app'/'ml'/'data'/'dataset_comentarios_basic21.csv', BASE_DIR/'dataset_comentarios_basic21.csv', Path('dataset_comentarios_basic21.csv')]
DATA_PATH=next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
OUT_DIR=BASE_DIR/'salidas'
df=pd.read_csv(DATA_PATH)
# ---------- Preprocesamiento base (APF3 original) ----------
PHONE=re.compile(r'(\+?51)?\s*9\d{2}[\s.-]?\d{3}[\s.-]?\d{3}'); EMAIL=re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'); REP=re.compile(r'(.)\1{2,}',re.I)
def clean_comment(t):
    c=str(t).lower().strip(); c=EMAIL.sub('<EMAIL>',c); c=PHONE.sub('<TEL>',c); c=REP.sub(r'\1',c); return re.sub(r'\s+',' ',c).strip()
# ---------- Preprocesamiento v2 (corregido) ----------
EMOJI=re.compile('[\U0001F300-\U0001FAFF☀-➿⭐❤]️?')
def clean_comment_v2(t):
    c=str(t).lower().strip()
    c=EMAIL.sub(' tokemail ',c); c=PHONE.sub(' toktel ',c)          # Ley 29733: enmascarar datos personales
    c=EMOJI.sub(' tokemoji ',c)                                     # FIX 1: los emojis ya no se pierden
    c=c.replace('?',' tokpregunta ').replace('¿',' tokpregunta ')    # FIX 2: la pregunta es una senal explicita
    c=''.join(ch for ch in unicodedata.normalize('NFD',c) if unicodedata.category(ch)!='Mn')  # FIX 3: tildes (guárdame = guardame)
    c=REP.sub(r'\1',c); c=re.sub(r'[^\w\s]',' ',c)
    return re.sub(r'\s+',' ',c).strip()
# ---------- FIX 4: correccion de etiqueta con regla de rotulado ----------
df['intencion_v2']=df['intencion']
df.loc[df.id_comentario=='COM0102','intencion_v2']='intencion_compra'
y1=df.intencion.values; y2=df.intencion_v2.values
itr,ite=train_test_split(df.index.values,test_size=.25,random_state=RS,stratify=y1)  # MISMA particion que el modelo base
cv=StratifiedKFold(5,shuffle=True,random_state=RS)
Xb=df.texto.apply(clean_comment).values; Xv=df.texto.apply(clean_comment_v2).values
out={}
# ---------- Diagnostico: texto vacio para el modelo base ----------
gb=GridSearchCV(Pipeline([('tfidf',TfidfVectorizer(sublinear_tf=True)),('clf',LogisticRegression(class_weight='balanced',max_iter=1000))]),
   {'tfidf__ngram_range':[(1,1),(1,2)],'tfidf__max_features':[2000,4000],'clf__C':[.5,1,2]},cv=cv,scoring='recall_macro',n_jobs=-1).fit(Xb[itr],y1[itr])
tf=gb.best_estimator_.named_steps['tfidf']
out['vacios_base']=[t for t in df.texto if tf.transform([clean_comment(t)]).nnz==0]
out['n_emoji']=int(df.texto.str.contains(EMOJI).sum())
# ---------- FIX 5: comparacion justa (misma metrica) base vs RF ----------
rf=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),max_features=3000)),('clf',RandomForestClassifier(n_estimators=100,max_depth=12,random_state=RS))])
sc={'acc':'accuracy','f1m':'f1_macro','rmac':'recall_macro'}
out['cv_train']={n:{k:round(float(v['test_'+k].mean()),4) for k in sc} for n,v in [('LR_base',cross_validate(gb.best_estimator_,Xb[itr],y1[itr],cv=cv,scoring=sc)),('RF_base',cross_validate(rf,Xb[itr],y1[itr],cv=cv,scoring=sc))]}
# ---------- Modelo v2: palabras + n-gramas de caracteres ----------
v2=Pipeline([('feats',FeatureUnion([('word',TfidfVectorizer(sublinear_tf=True)),('char',TfidfVectorizer(sublinear_tf=True,analyzer='char_wb'))])),('clf',LogisticRegression(class_weight='balanced',max_iter=2000))])
gv=GridSearchCV(v2,{'feats__word__ngram_range':[(1,1),(1,2)],'feats__char__ngram_range':[(2,4),(2,5)],'clf__C':[1,2,5,10]},cv=cv,scoring='f1_macro',n_jobs=-1).fit(Xv[itr],y2[itr])
out['params_base']=str(gb.best_params_); out['params_v2']=str(gv.best_params_); out['cv_v2_f1m']=round(gv.best_score_,4)
def mets(yt,p): return {'Accuracy':accuracy_score(yt,p),'Precision compra':precision_score(yt,p,labels=['intencion_compra'],average='micro',zero_division=0),'Recall compra':recall_score(yt,p,labels=['intencion_compra'],average='micro'),'Recall spam':recall_score(yt,p,labels=['spam'],average='micro'),'F1 macro':f1_score(yt,p,average='macro')}
dummy=DummyClassifier(strategy='most_frequent').fit(Xb[itr],y1[itr])
pd_,pb,pv=dummy.predict(Xb[ite]),gb.predict(Xb[ite]),gv.predict(Xv[ite])
tab=pd.DataFrame({'Dummy (linea base)':mets(y2[ite],pd_),'LR base (APF3)':mets(y2[ite],pb),'LR v2 (corregido)':mets(y2[ite],pv)}).T.round(4)
out['test']=tab.to_dict('index')
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; m=z/d*np.sqrt(p*(1-p)/n+z*z/(4*n*n)); return [round(max(0,c-m),4),round(min(1,c+m),4)]
for n,p in [('base',pb),('v2',pv)]:
    tp=int(((y2[ite]=='intencion_compra')&(p=='intencion_compra')).sum()); npos=int((y2[ite]=='intencion_compra').sum()); ok=int((y2[ite]==p).sum())
    out['wilson_'+n]={'recall_compra':[tp,npos,wilson(tp,npos)],'accuracy':[ok,len(ite),wilson(ok,len(ite))]}
out['errores_base']=[[df.texto[i],y2[i],q] for i,q in zip(ite,pb) if y2[i]!=q]
out['errores_v2']=[[df.texto[i],y2[i],q] for i,q in zip(ite,pv) if y2[i]!=q]
out['cm_base']=confusion_matrix(y2[ite],pb,labels=CL).tolist(); out['cm_v2']=confusion_matrix(y2[ite],pv,labels=CL).tolist()
# ---------- Robustez: CV repetida 5x10 sobre los 250 ----------
rcv=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=RS)
sc2={'acc':'accuracy','f1m':'f1_macro','rc':make_scorer(recall_score,labels=['intencion_compra'],average='micro'),'rspam':make_scorer(recall_score,labels=['spam'],average='micro')}
out['rcv']={n:{k:[round(float(r['test_'+k].mean()),4),round(float(r['test_'+k].std()),4)] for k in sc2} for n,r in [('base',cross_validate(gb.best_estimator_,Xb,y2,cv=rcv,scoring=sc2)),('v2',cross_validate(gv.best_estimator_,Xv,y2,cv=rcv,scoring=sc2))]}
# ---------- Prueba de estres (24 comentarios nuevos escritos por el equipo, NO usados para elegir el modelo) ----------
stress=[("separáme el top en S 🙏","intencion_compra"),("SEPARAMEEE EL VESTIDO ROJO","intencion_compra"),("lo kiero en talla m","intencion_compra"),("yapeo ahorita, me lo guardas?","intencion_compra"),("ya pague por plin, separenme la blusa","intencion_compra"),("me lo llevo!!!","intencion_compra"),("dónde les deposito?","intencion_compra"),("apartame dos","intencion_compra"),
("cuánto cuesta el envío a Huánuco?","consulta"),("tienen en talla XS?","consulta"),("q precio tiene la casaca","consulta"),("la blusa es de algodón?","consulta"),("aceptan yape?","consulta"),("hasta qué hora es el live?","consulta"),("si llevo 4 me hacen precio?","consulta"),("hay delivery a los olivos","consulta"),
("😍😍😍","spam"),("🔥🔥","spam"),("👏👏 bravo","spam"),("holaaaa saludos desde tumbes","spam"),("que bonito todo ❤️","spam"),("buenas noches a todas","spam"),("gracias amiga","spam"),("sigueme en tiktok","spam")]
st=pd.DataFrame(stress,columns=['texto','real']); st['pred_base']=gb.predict(st.texto.apply(clean_comment)); st['pred_v2']=gv.predict(st.texto.apply(clean_comment_v2))
out['stress']={'base':{k:round(v,4) for k,v in mets(st.real,st.pred_base).items()},'v2':{k:round(v,4) for k,v in mets(st.real,st.pred_v2).items()},'tabla':st.values.tolist()}
# ---------- Latencia ----------
for n,m,f in [('base',gb.best_estimator_,clean_comment),('v2',gv.best_estimator_,f'clean_comment_v2')]:
    fn=clean_comment if n=='base' else clean_comment_v2; t=time.perf_counter()
    for _ in range(500): m.predict([fn('separame el top negro talla m')])
    out['lat_ms_'+n]=round((time.perf_counter()-t)/500*1000,3)
# ---------- Interpretabilidad v2 ----------
names=gv.best_estimator_.named_steps['feats'].get_feature_names_out(); coef=gv.best_estimator_.named_steps['clf'].coef_
out['top_v2']={c:[names[j].split('__')[1] for j in np.argsort(coef[i])[::-1][:8]] for i,c in enumerate(gv.best_estimator_.classes_)}
out['nfeat_v2']=len(names)
# ---------- Exportar ----------
os.makedirs(OUT_DIR,exist_ok=True)
df.drop(columns=['intencion']).rename(columns={'intencion_v2':'intencion'})[pd.read_csv(DATA_PATH).columns].to_csv(OUT_DIR/'dataset_comentarios_basic21_v2.csv',index=False)
joblib.dump(gv.best_estimator_,OUT_DIR/'intent_pipeline_v2.joblib')
json.dump(out,open(OUT_DIR/'resultados.json','w',encoding='utf-8'),ensure_ascii=False,indent=1,default=str)
# ---------- Figuras ----------
fig,ax=plt.subplots(1,2,figsize=(10,4))
for a,cm,t in [(ax[0],out['cm_base'],'Modelo base (APF3)'),(ax[1],out['cm_v2'],'Modelo v2 (corregido)')]:
    a.imshow(cm,cmap='Blues'); a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(['consulta','compra','spam']); a.set_yticklabels(['consulta','compra','spam'])
    for i in range(3):
        for j in range(3): a.text(j,i,cm[i][j],ha='center',va='center',color='white' if cm[i][j]>15 else 'black',fontsize=13)
    a.set_title(t); a.set_xlabel('Predicción'); a.set_ylabel('Real')
plt.tight_layout(); plt.savefig(OUT_DIR/'fig_matrices.png',dpi=160)
fig,ax=plt.subplots(figsize=(8,4)); ks=['acc','f1m','rc','rspam']; lab=['Accuracy','F1 macro','Recall compra','Recall spam']; x=np.arange(4)
for k,(n,c) in enumerate([('base','#9ca3af'),('v2','#2563eb')]):
    m=[out['rcv'][n][q][0] for q in ks]; s=[out['rcv'][n][q][1] for q in ks]
    ax.bar(x+(k-.5)*.38,m,.38,yerr=s,capsize=4,color=c,label='Base (APF3)' if n=='base' else 'v2 (corregido)')
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(.6,1.05); ax.axhline(.85,ls='--',color='#dc2626',lw=1); ax.text(3.45,.855,'meta 0.85',color='#dc2626',fontsize=8,ha='right')
ax.set_title('Validación cruzada repetida 5×10 (media ± desv. estándar)'); ax.legend(loc='lower left'); plt.tight_layout(); plt.savefig(OUT_DIR/'fig_cv_repetida.png',dpi=160)
print(json.dumps({k:out[k] for k in ['params_base','params_v2','cv_v2_f1m','cv_train','test','wilson_base','wilson_v2','rcv','stress','lat_ms_base','lat_ms_v2','top_v2','nfeat_v2','vacios_base','n_emoji','errores_base','errores_v2']},ensure_ascii=False,indent=0,default=str))
