# The Good Parts Only bench. The notebook's cells call these functions. Photos: VisA (Amazon Science), CC BY 4.0, cropped, straightened and edited.
import io,os,re,json,textwrap,zipfile,hashlib,urllib.request,time
import numpy as np, matplotlib.pyplot as plt
from PIL import Image
RULE_CATCH,RULE_OUT=.9,2
PILE={'Friday pile':'F','Monday morning pile':'M'}; TRUCK={'Friday crate':'G','Monday crate':'N'}; TRAY={'Tray A (Monday)':'A','Tray B (Tuesday)':'B','Tray C (Wednesday)':'C','Tray D (Thursday)':'D','Tray E (Sunday night)':'E'}
HOW={'strangest square':'max','10 strangest squares':'top10','average of the whole board':'mean'}
INK,OK,BAD,LINE='#22262b','#5b7f95','#c8451b','#22262b'
CLOCK={'charger':(3.5,8),'sensor':(0,8)}   # the hours of the Monday morning pile, first board to last
class B: name='';D=None;Z=None;cam=None;runs=[];final=None;cache={};monday=False;okay=set();arm=None
def _say(*a):   # Colab doesn't wrap long lines
    for l in ' '.join(map(str,a)).split('\n'): print(textwrap.fill(l,105,subsequent_indent=' '*(len(l)-len(l.lstrip())),break_long_words=False,break_on_hyphens=False) if len(l)>105 else l)
def _tall():   # Colab hides the top of a tall picture unless this is on
    try: from google.colab import output; output.no_vertical_scroll()
    except Exception: pass
def start(name,folder='',kind='charger'):
    """load the numbers and photos"""
    if not name.strip(): _say('Type your first name in the box, then press play again.'); return
    def get(f):
        if folder.startswith('http'):
            if not os.path.exists(f): urllib.request.urlretrieve(f'{folder}/{f}',f)
            return f
        return os.path.join(folder,f)
    B.name=name.strip(); B.D=dict(np.load(get(f'{kind}_numbers.npz'))); B.Z=zipfile.ZipFile(get(f'{kind}_photos.zip')); B.cam=None; B.cache={}; B.kind=kind
    n=sum(len(B.D['k_'+p]) for p in B.D['piles']); B.lab={}
    key=np.random.default_rng(500)
    for p in B.D['piles']: B.lab[p]=(B.D['k_'+p]^key.integers(0,2,len(B.D['k_'+p])).astype(np.uint8)).astype(bool)
    _say(f'Ready, {B.name}. {n} boards are loaded. Every board has a number, and the letter says where it came from.')
    if kind=='charger': _board_map()
PARTS=[('USB plug',85,205,-40,205,'right'),('Charge lights',409,68,409,-26,'center'),('R1',300,102,300,-26,'center'),('R2',377,150,600,140,'left'),('R3',433,150,600,170,'left'),('R4',285,365,285,436,'center'),('C1',296,253,205,436,'center'),('C2',492,234,600,234,'left'),('Charging chip',395,278,395,436,'center'),('Power in',98,55,-40,55,'right'),('Power in',94,357,-40,357,'right'),('To the battery',503,65,600,65,'left'),('To the battery',499,370,600,370,'left')]
def _board_map():
    """a good charger board, with the name of every part"""
    f,a=plt.subplots(figsize=(11,5.9)); a.imshow(_photo('A005')); a.axis('off'); a.set_xlim(-175,735); a.set_ylim(455,-52)
    for n,x,y,tx,ty,h in PARTS: a.annotate(n,(x,y),(tx,ty),fontsize=12,color=INK,ha=h,va='center',arrowprops=dict(arrowstyle='-',color=INK,lw=1.1,shrinkA=2,shrinkB=0)); a.plot(x,y,'o',ms=6,mfc='white',mec=INK)
    a.set_title('This is a good charger board, number A005.',fontsize=14,color=INK); plt.tight_layout(); plt.show()
def _need(cam=True):
    if B.D is None: _say('Press play on Start here first. Then press play here again.'); return False
    if cam and B.cam is None: _say('Press play on My camera first. Then press play here again.'); return False
    _tall(); return True
def _set():   # the settings the camera is using now, in one line
    c=B.cam; return f'trays {", ".join(c["trays"])}'+(f' without {", ".join(c["out"])}' if c['out'] else '')+f' | {c["scoring"]} | cutoff {c["cutoff"]:g} | Straighten {"on" if c["straight"] else "off"} | Match the light {"on" if c["match"] else "off"}'
def _cam(): return repr(sorted(B.cam.items()))
def _again(key):   # True on the second press with nothing changed. The first press only shows what will happen
    a,B.arm=B.arm,(key,time.time()); go=bool(a and a[0]==key and time.time()-a[1]>1); B.arm=None if go else B.arm; return go
def _z(v):   # two decimals, or more when that would look the same as the cutoff
    c=B.cam['cutoff']; return next((s for s in (f'{v:.{d}f}' for d in (2,3,4)) if float(s)!=c),f'{v:.5f}')
def _num(p,match): return B.D[('m_' if match and 'm_'+p in B.D else 'x_')+p].astype(np.float32)*B.D['scale']
def _photo(b,match=False):
    im=np.asarray(Image.open(io.BytesIO(B.Z.read(b+'.jpg'))).convert('RGB'))
    if match: v=(im/255.)**2.2; im=(255*np.clip(v*(B.D['ref'][::-1]/v[20:-20,30:-20].reshape(-1,3).mean(0)),0,1)**(1/2.2)).astype(np.uint8)
    return im
def _ids(p): return [f'{p}{k+1:03d}' for k in range(len(B.D['k_'+p]))]
# ---- the method: compare every square with the same place on every good board the camera learned from
def _spots(T,L):
    N,h,w,d=T.shape; out=np.full((N,h,w),np.inf,np.float32); t2,l2=(T**2).sum(-1),(L**2).sum(-1); Tt=T.transpose(1,2,0,3)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            ys,xs=slice(max(0,dy),h+min(0,dy)),slice(max(0,dx),w+min(0,dx)); y2,x2=slice(max(0,-dy),h+min(0,-dy)),slice(max(0,-dx),w+min(0,-dx))
            far=t2[:,ys,xs].transpose(1,2,0)[...,None]+l2[:,y2,x2].transpose(1,2,0)[:,:,None,:]-2*(Tt[ys,xs]@L[:,y2,x2].transpose(1,2,3,0)); out[:,ys,xs]=np.minimum(out[:,ys,xs],far.min(-1).transpose(2,0,1))
    return np.sqrt(np.maximum(out,0))
def _normal(L):
    n=np.median(np.stack([_spots(L[i:i+1],np.delete(L,i,0))[0] for i in range(len(L))]),0); return np.maximum(n,.4*np.median(n))
def _board(s,how): f=np.sort(s.reshape(len(s),-1),1); return {'max':f[:,-1],'top10':f[:,-10:].mean(1),'mean':f.mean(1)}[how]
def _map(p):
    k=(p,B.cam['learn'],B.cam['match'])
    if k not in B.cache:
        g=(B.cam['learn'],B.cam['match'])
        if g not in B.cache: L=np.concatenate([_num(b[0],B.cam['match'])[[int(b[1:])-1]] for b in B.cam['learn']]); B.cache[g]=(L,_normal(L))
        L,n=B.cache[g]; B.cache[k]=np.concatenate([_spots(q,L) for q in np.array_split(_num(p,B.cam['match']),6)])/n
    return B.cache[k]
def _score(p): return _board(_map(p),B.cam['how'])
def _verdict(z,bad,c):
    caught,out=int((z[bad]>c).sum()),int((z[~bad]>c).sum()); return caught,int(bad.sum()),out,int((~bad).sum())
def _passes(c,nb,o,ng): return c>=RULE_CATCH*nb-1e-9 and 100*o/ng<=RULE_OUT+1e-9
# ---- cells
def camera(trays,leave_out='',straighten=False,match_the_light=False,scoring='10 strangest squares',cutoff=3.0):
    if not _need(0): return
    t=[TRAY.get(x,x) for x in trays]
    if not t: _say('Tick at least one tray. The camera needs good boards to learn from.'); return
    if len(t)>3: _say(f'You ticked {len(t)} trays. The computer on the line has room for 3. Untick {len(t)-3}, then press play again.'+(' Your camera still has its old settings.' if B.cam else '')); return
    out=[]; 
    for w in re.findall(r'[A-Za-z]+\s*-?\s*\d+',leave_out): L,n=re.match(r'([A-Za-z]+)\s*-?\s*(\d+)',w).groups(); out.append(f'{L.upper()}{int(n):03d}')
    every=[b for p in t for b in _ids(p)]; odd=[b for b in out if b not in every]; learn=tuple(b for b in every if b not in out)
    B.cam=dict(trays=''.join(t),out=tuple(b for b in out if b in every),learn=learn,straight=bool(straighten),match=bool(match_the_light),how=HOW.get(scoring,scoring),scoring=scoring,cutoff=float(cutoff)); t0=time.time(); _map('F')
    _say(f'The camera learned from {len(learn)} boards: trays {", ".join(t)}'+(f', without {", ".join(B.cam["out"])}' if B.cam['out'] else '')+'.')
    if odd: _say('Not in the trays you ticked, so nothing changed for:',', '.join(odd))
    if re.search(r'\d',re.sub(r'[A-Za-z]+\s*-?\s*\d+','',leave_out)): _say('A number in Leave these boards out has no letter, so the camera skipped it. Add the tray\'s letter, like D007.')
    if 'E' in t and not B.monday: _say("If you're on Mission 2 or 3, untick Tray E. It doesn't get filled until Sunday night.")
    _say(f'Scoring: {scoring}.  Cutoff: {cutoff:g}.  Straighten: {"on" if straighten else "off"}.  Match the light: {"on" if match_the_light else "off"}.')
def _overlay(ax,b,title=''):
    p,k=b[0],int(b[1:])-1; im=_photo(b,B.cam['match']); m=_map(p)[k]; h,w=im.shape[:2]; up=np.asarray(Image.fromarray(m.astype(np.float32)).resize((w,h),Image.BICUBIC)); a=np.clip((up-2)/5,0,1)[...,None]*.75
    ax.imshow((im*(1-a)+np.array([255,40,0])*a).astype(np.uint8)); ax.set_title(title,fontsize=11,color=INK); ax.axis('off')
def _grid(bs,titles=None,cols=5,w=3.1,over=False,match=False):
    if not bs: return
    r=-(-len(bs)//cols); h0,w0=_photo(bs[0]).shape[:2]; f,a=plt.subplots(r,cols,figsize=(w*cols,(w*h0/w0+.35)*r),squeeze=False); a=a.ravel()
    for x in a: x.axis('off')
    for i,b in enumerate(bs):
        t=titles[i] if titles else b
        if over: _overlay(a[i],b,t)
        else: a[i].imshow(_photo(b,match)); a[i].set_title(t,fontsize=11,color=INK)
    plt.tight_layout(); plt.show()
_EMPTY='Tray E gets filled on Sunday night. Check your camera on the Monday morning pile first, and then this tray opens.'
def look(board):
    """one board: the photo, and where it looks strange"""
    if not _need(): return
    b=board.strip().upper(); m=re.match(r'([A-Z])\D*(\d+)$',b); b=f'{m[1]}{int(m[2]):03d}' if m else b
    if not m or b[0] not in 'ABCDEFM' or b not in _ids(b[0]): _say('Type a board number like F012. F is the Friday pile, M is the Monday morning pile, and A to E are the trays.'); return
    if b[0]=='E' and not B.monday: _say(_EMPTY); return
    z=_score(b[0])[int(b[1:])-1]; f,a=plt.subplots(1,2,figsize=(13,5)); a[0].imshow(_photo(b,B.cam['match'])); a[0].axis('off'); a[0].set_title(b,fontsize=13); _overlay(a[1],b,'Red = stranger than normal'); plt.tight_layout(); plt.show()
    c=B.cam['cutoff']; _say(f'{b}: strangeness score {_z(z)}. Your cutoff is {c:g}, so the camera '+('pulls this board off the line.' if z>c else 'lets this board through.'))
    if b in B.cam['learn']: _say('The camera learned from this board, so it always looks normal to the camera.')
def tray(which):
    """every board in a tray"""
    if not _need(0): return
    p=TRAY.get(which,which)
    if p=='E' and not B.monday: _say(_EMPTY); return
    _grid(_ids(p),cols=5,w=3.4,match=bool(B.cam and B.cam['match']))
def check(pile='Friday pile'):
    """the boards a person already sorted"""
    if not _need(): return
    p=PILE.get(pile,pile); B.monday=B.monday or p=='M'; z,bad,c=_score(p),B.lab[p],B.cam['cutoff']; v=_verdict(z,bad,c); ids=np.array(_ids(p)); rng=np.random.default_rng(0)
    f,a=plt.subplots(figsize=(12,2.9)); top=max(8,min(14,z.max()+.5)) if B.cam['how']!='mean' else max(3,z.max()+.2)
    top=max(top,c+.3)
    a.scatter(np.minimum(z[~bad],top),1+rng.uniform(-.28,.28,(~bad).sum()),s=26,c=OK,alpha=.75); a.scatter(np.minimum(z[bad],top),0+rng.uniform(-.2,.2,bad.sum()),s=54,c=BAD,marker='X'); a.axvline(c,color=LINE,lw=2); a.text(c,1.62,f' cutoff {c:g} ',fontsize=11,ha='right' if c>.85*top else 'left'); a.axvspan(c,top+.2,color=BAD,alpha=.07)
    a.set_yticks([0,1]); a.set_yticklabels([f'{v[1]} broken',f'{v[3]} good'],fontsize=12); a.set_ylim(-.5,1.85); a.set_xlim(0,top+.2); a.set_xlabel('strangeness score (higher = stranger). Everything to the right of the line gets thrown out.',fontsize=11); [a.spines[s].set_visible(False) for s in ('top','right','left')]; plt.tight_layout(); plt.show()
    if B.cam['straight']: mv=B.D['v_'+p][:,1]; _say(f'Straighten moved these photos {np.median(mv):.1f} pixels on average. A board is {_photo(ids[0]).shape[1]} pixels wide.')
    B.okay|={_cam()} if p=='M' and _passes(*v) else set();
    _say(f'{pile}: caught {v[0]} of {v[1]} broken boards. Threw out {v[2]} of {v[3]} good boards.'); _say("That meets the factory's rule on this pile." if _passes(*v) else "The factory's rule: catch 9 of 10 broken boards, and throw out no more than 2 of 100 good ones. This doesn't meet it yet.")
    _say('Settings used:',_set()); _say('Not what you see in My camera? Press play on My camera first, and then here again.')
    fa=ids[~bad&(z>c)]; ms=ids[bad&(z<=c)]; got=ids[bad&(z>c)]
    if len(got): _say('\nBroken boards it caught:',', '.join(got))
    if len(ms): _say('\nBroken boards the camera let through:',', '.join(ms)); _grid(list(ms[:5]),[f'{b}  score {_z(z[int(b[1:])-1])}' for b in ms[:5]],over=True)
    if len(fa): _say(f'\nGood boards it threw out ({len(fa)}):',', '.join(fa[:30])+(' ...' if len(fa)>30 else '')); pick=fa[np.linspace(0,len(fa)-1,min(5,len(fa))).astype(int)]; _grid(list(pick),[f'{b}  score {_z(z[int(b[1:])-1])}' for b in pick],over=True)
def side_by_side(shuffle=1):
    """good boards from Friday next to good boards from this morning"""
    if not _need(0): return
    m=bool(B.cam and B.cam['match']); r=np.random.default_rng(int(shuffle)); q={p:[f'{p}{k+1:03d}' for k in np.sort(r.permutation(np.where(~B.lab[p])[0])[:4])] for p in 'FM'}
    _say('Top row: Friday. Bottom row: this morning, earliest to latest. All 8 are good boards.'+(' Match the light is on.' if m else '')); _grid(q['F']+q['M'],cols=4,w=3.9,match=m)
def where(pile='Monday morning pile'):
    """the places on the board that set off the false alarms"""
    if not _need(): return
    p=PILE.get(pile,pile); z=_score(p); fa=np.where(~B.lab[p]&(z>B.cam['cutoff']))[0]
    if len(fa)<4: _say(f'{pile}, cutoff {B.cam["cutoff"]:g}. Good boards thrown out: {len(fa)}. That is too few to draw a pattern.'); return
    s=_map(p)[fa]; t10=np.sort(s.reshape(len(fa),-1),1)[:,-10][:,None,None]; hit=(s>=t10).mean(0); im=_photo(f'{p}{fa[-1]+1:03d}',B.cam['match']); h,w=im.shape[:2]; up=np.clip(np.asarray(Image.fromarray(hit.astype(np.float32)).resize((w,h),Image.BICUBIC)),0,1)
    f,a=plt.subplots(figsize=(8.2,6)); t=np.clip(up*1.6,0,.85)[...,None]; a.imshow(((im*.45+130).clip(0,255)*(1-t)+plt.get_cmap('Reds')(up)[...,:3]*255*t).astype(np.uint8)); k=plt.cm.ScalarMappable(plt.Normalize(0,1),'Reds'); a.axis('off'); a.set_title(f'{len(fa)} good boards thrown out: where they looked strangest',fontsize=13); f.colorbar(k,ax=a,shrink=.75,label='share of these boards'); plt.tight_layout(); plt.show()
def shift(pile='Monday morning pile'):
    """measurements through the shift, board by board"""
    if not _need(): return
    f,a=plt.subplots(3,1,figsize=(12,7.4),sharex=True); n=len(B.lab['F']); 
    for j,p in enumerate('FM'):
        x=np.arange(len(B.lab[p]))+1+j*(n+6); g=~B.lab[p]
        for r,y in enumerate((_score(p),B.D['v_'+p][:,0],B.D['v_'+p][:,1])): a[r].plot(x[g],y[g],'o',ms=4,color=OK)
    t0,t1=CLOCK[B.kind]; m=len(B.lab['M']); hrs=[h for h in range(int(np.ceil(t0)),int(t1)+1) if t1-t0<6 or h%2==0]
    a[2].set_xticks([n/2]+[n+7+(h-t0)/(t1-t0)*(m-1) for h in hrs]); a[2].set_xticklabels(['Friday']+[('12' if h==0 else str(h))+' a.m.' for h in hrs],fontsize=11); a[0].set_title('Each dot is one good board, in the order it came down the line.   Left: Friday.   Right: Monday morning.',fontsize=12,color=INK)
    a[0].axhline(B.cam['cutoff'],color=LINE,lw=1.5); a[0].set_ylabel('strangeness\nscore'); a[1].set_ylabel('brightness of\nthe photo (0-100)'); a[1].set_ylim(0,60); a[2].set_ylabel('distance from its\nusual spot (pixels)'); a[2].set_ylim(0,20)
    for q in a: q.axvline(n+3.5,color='#999',lw=1,ls=':'); [q.spines[s].set_visible(False) for s in ('top','right')]
    plt.tight_layout(); plt.show()
    mid=[[np.median((_score(p) if r==0 else B.D['v_'+p][:,r-1])[~B.lab[p]]) for p in 'FM'] for r in range(3)]
    _say('The middle dot of each chart       Friday   This morning'); [_say(f'  {k:<32}{u[0]:>7.1f}{u[1]:>12.1f}') for k,u in zip(('Strangeness score','Brightness','Distance from its usual spot'),mid)]
    if B.cam['match']: _say('\nMatch the light is on. The brightness chart shows the photos before that fix.')
def how_sure():
    """one camera, ten different groups of 10 broken boards"""
    if not _need(0): return
    g=[int(x) for x in B.D['tens']]; f,a=plt.subplots(figsize=(10,3.2)); a.bar(range(1,11),g,color=[OK if x>=9 else BAD for x in g],width=.7); [a.text(i+1,x+.15,x,ha='center',fontsize=12) for i,x in enumerate(g)]; a.axhline(9,color=LINE,lw=1.2,ls='--'); a.set_ylim(0,11.5); a.set_xticks(range(1,11)); a.set_xlabel('group'); a.set_ylabel('caught, out of 10'); a.set_title('One camera, one cutoff, ten different groups of 10 broken sensors',fontsize=12); [a.spines[s].set_visible(False) for s in ('top','right')]; plt.tight_layout(); plt.show()
    _say(f'The camera never changed. It caught {sum(g)} of all 100. But one group of 10 said {min(g)} and another said {max(g)}.'); _say('Your Friday pile has 10 broken boards too. Read your catch rate as a rough guess.')
def reject_bin(boards_a_day=5000):
    """what one day at this camera's rates puts in the reject bin"""
    if not _need(): return
    c,nb,o,ng=_run('F'); n=int(boards_a_day); bad=n/500; good=n-bad; hit=round(bad*c/nb); miss=round(bad)-hit; toss=round(good*o/ng); t=hit+toss
    cols=60; q=np.arange(t); f,a=plt.subplots(figsize=(12,max(1.3,.2*(t//cols+1)+.6))); red=np.zeros(t,bool); red[np.random.default_rng(3).permutation(t)[:hit]]=True
    a.scatter(q%cols,-(q//cols),s=52,c=np.where(red,BAD,'#b9c7d0'),marker='s'); a.set_xlim(-1,cols); a.set_ylim(-(max(t-1,0)//cols)-.8,.8); a.axis('off'); a.set_title(f'The reject bin after one day: {t} boards. Orange = broken.',fontsize=13,color=INK,loc='left'); plt.tight_layout(); plt.show()
    _say(f'{n:,} boards come down the line in a day. 1 in 500 is broken, so that is {round(bad)} broken boards.'); _say(f'At the rates from your Friday pile, the camera catches {hit} and lets {miss} go to a customer.'); _say(f'It also throws out {toss} good boards. A person has to check all {t} boards in the bin by hand.')
def _wall():
    ids=np.array(_ids('Z'))[B.lab['Z']]; z=_score('Z')[B.lab['Z']]; c=B.cam['cutoff']; hit=z>c; ids=np.concatenate([ids[hit],ids[~hit]]); n=int(hit.sum()); h0,w0=_photo(ids[0]).shape[:2]; r=4; f,a=plt.subplots(r,5,figsize=(15,(3*h0/w0+.33)*r+.9)); a=a.ravel()
    for i,b in enumerate(ids): _overlay(a[i],b,'caught' if i<n else 'got through'); a[i].title.set_color(OK if i<n else BAD)
    f.suptitle(f"{B.name}'s camera.  Broken boards it learned from: {sum(B.lab[b[0]][int(b[1:])-1] for b in B.cam['learn'])}.  Broken boards it caught: {n} of {len(ids)}.",fontsize=19,color=INK); plt.tight_layout(rect=(0,0,1,.985)); plt.show()
# ---- codes
_A='23456789ABCDEFGHJKLMNPQRSTUVWXYZ'; _K=b'halberd-andon-4'
def _pack(kind,truck,caught,out,used):
    c=B.cam; leftE=[b for b in c['out'] if b[0]=='E']; badE=[f'E{k+1:03d}' for k in np.where(B.lab['E'])[0]]; badD=[f'D{k+1:03d}' for k in np.where(B.lab['D'])[0]]; m=lambda L:sum(1<<i for i,b in enumerate(L) if b in c['out']); goods=sum(b not in badE+badD for b in c['out'])
    v=0
    for x,n in ((kind,2),(truck,2),(min(caught,31),5),(min(out,127),7),(used,2),(sum(1<<'ABCDE'.index(t) for t in c['trays']),5),(m(badE),3),(m(badD),2),(min(goods,15),4),(int(c['match']),1),(int(c['straight']),1),(['max','top10','mean'].index(c['how']),2),(min(int(round(c['cutoff']*100)),1023),10),(int(hashlib.sha256(B.name.lower().encode()).hexdigest(),16)%1024,10)): v=(v<<n)|x
    h=int(hashlib.sha256(_K+v.to_bytes(8,'big')).hexdigest(),16); chk=h&0xFFFFFF; pad=int(hashlib.sha256(_K+chk.to_bytes(3,'big')).hexdigest(),16)&((1<<56)-1); n=((v^pad)<<24)|chk; s=''.join(_A[(n>>5*i)&31] for i in range(15,-1,-1)); return ('GPF-' if kind==2 else 'GPS-')+'-'.join(s[i:i+4] for i in range(0,16,4))
def unpack(code):
    s=re.sub(r'[^A-Z0-9]','',code.upper()); pre,s=s[:3],s[3:]
    if len(s)!=16 or any(x not in _A for x in s): return None
    n=0
    for x in s: n=(n<<5)|_A.index(x)
    chk=n&0xFFFFFF; v=(n>>24)^(int(hashlib.sha256(_K+chk.to_bytes(3,'big')).hexdigest(),16)&((1<<56)-1))
    if int(hashlib.sha256(_K+v.to_bytes(8,'big')).hexdigest(),16)&0xFFFFFF!=chk: return None
    o={}
    for k,w in reversed((('kind',2),('truck',2),('caught',5),('out',7),('used',2),('trays',5),('leftE',3),('leftD',2),('leftgood',4),('match',1),('straight',1),('how',2),('cutoff',10),('name',10))): o[k]=v&((1<<w)-1); v>>=w
    return o
def _run(p): z,bad=_score(p),B.lab[p]; return _verdict(z,bad,B.cam['cutoff'])
def _card(title,v): 
    ok=_passes(*v); _say('='*62); _say(title); _say(f'   Broken boards caught:    {v[0]} of {v[1]}   (the rule: 18 or more)'); _say(f'   Good boards thrown out:  {v[2]} of {v[3]}   (the rule: 2 or fewer)'); _say('   '+("MEETS THE FACTORY'S RULE" if ok else "DOES NOT MEET THE FACTORY'S RULE")); _say('='*62)
def scoreboard(truck='Friday crate',last_ticket=''):
    """120 boards you never see. The rule is 3 runs, Friday and Monday together. The ticket carries the count from one visit to the next."""
    if not _need(): return
    t=unpack(last_ticket) if last_ticket.strip() else None
    if last_ticket.strip() and not t: _say("That ticket doesn't match. Copy the whole ticket, from GPS to the last letter."); return
    p=TRUCK.get(truck,truck); now=(p,_cam())
    if B.runs and B.runs[-1] and B.runs[-1][0]==now: _say("Same camera, same crate, so this didn't use a run. Here is your last score again."); _card(*B.runs[-1][1]); _say('Your newest ticket:',B.runs[-1][2]); _say('Runs left:',3-len(B.runs)); return
    used=max(len(B.runs),t['used'] if t else 0)
    if used>=3: _say('You have used all 3 scoreboard runs. The final run is the one left.'); return
    if not _again((now,used)):
        _say(f'Nothing has run yet. This is what will run:\n\n   {truck}, run {used+1} of 3\n   {_set()}')
        if not B.runs: _say(f'\nThe ticket you pasted says you have used {used} of your 3 runs. Is it your newest ticket? If it isn\'t, paste the newest one first.' if t else '\nLast ticket is empty, so this counts as your first run. Did you run the scoreboard on another visit? Paste your newest ticket first.')
        _say('\nTo run it, press play again.'); return
    v=_run(p); used+=1; card=(f'SCOREBOARD RUN {used} of 3: {truck}, 120 boards nobody has shown you',v); ticket=_pack(1,"GNZ".index(p),v[0],v[2],used); B.runs+= [None]*(used-1-len(B.runs))+[(now,card,ticket)]; _card(*card)
    _say('Your newest ticket:',ticket); _say('Runs left:',3-used); _say('Copy this ticket, and paste it in Last ticket now, over the old one. The notebook forgets your runs when you close it, and the ticket remembers them.')
def final_run():
    """Tuesday's crate. The first run is the one that counts"""
    if not _need(): return
    if B.final: _say('You already did your final run. Here it is again. Did your reviewer ask you for a second try? The steps are in the description below the Mission 5 video.'); _card(*B.final[0]); _say('Your final score code:',B.final[1]); c=B.cam; B.cam=B.final[2]; _wall(); B.cam=c; return
    if _cam() not in B.okay: _say(f'The crate is still closed. These settings haven\'t passed the Monday morning pile on this visit:\n\n   {_set()}\n\nPlay Check my camera on the Monday morning pile. When it meets the factory\'s rule, come back here.'); return
    if not _again(_cam()): _say(f'Nothing has run yet. This is the camera that will sort Tuesday\'s crate:\n\n   {_set()}\n\nYour first final run is the one you turn in. Did you do it already, on another visit? Then stop here, and turn in that code, unless your reviewer asked you for a second try.\n\nTo open the crate, press play again.'); return
    v=_run('Z'); t=f"FINAL RUN: Tuesday's crate, 120 boards nobody has seen"; code=_pack(2,2,v[0],v[2],min(len(B.runs),3)); B.final=((t,v),code,dict(B.cam)); _card(t,v); _say('Your final score code:',code); _say('Copy the code and both numbers into a note now, because the notebook forgets them when you close it. Your first final run is the one you turn in. If this is a second try that your reviewer asked for, turn in both codes.' ); _passes(*v) or _say('Your camera missed the rule on this crate. Turn in the code anyway, and write the true numbers in your report.'); _say('\nThe 20 broken boards that were in the crate. Red shows where each one looked strange.'); _wall()
