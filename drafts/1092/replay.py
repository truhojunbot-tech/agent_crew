"""Read-only 30-day replay of the cut rule. argv: crew variant(direct|carrier|git)"""
import sys,os,json,re,collections,itertools,heapq,time,dataclasses as dc
SP='.'  # folder with the database copies
sys.path[:0]=[SP+'/cut_s5',SP+'/rf/p/src']
import base_reader as b
from pathlib import Path
from rule import *
crew,variant=sys.argv[1:3]
END=b.timestamp('2026-12-31T04:07:00Z'); START=END-30*86400
H=Path.home()/'.agent_crew'; git=b.Git(H/'worktrees'/crew/'codex'); default={'alfred':'master','claude_autonomous_trader':'master','apify-forge':'master'}.get(crew,'main')
cf=Path(SP)/'cut'/f'cache_{crew}.json'; cache=json.loads(cf.read_text()) if cf.exists() else {}
def memo(key,fn):
    k='|'.join(map(str,key))
    if k not in cache: cache[k]=fn()
    return cache[k]
delta=lambda h,br,at: memo(('d',h,br,git.tip(br,at)),lambda: git.delta(h,br,at)) if h and at else None
contains=lambda a,c: memo(('c',a,c),lambda: git.contains(a,c)) if a and c else None
EMPTY=b.digest(b'')
rows=b.read_rows(H/crew/'tasks.db',END); ids={r['task_id']:r for r in rows}
reviewed=collections.defaultdict(list)
for r in rows:
    if r['task_type']!='implement' and r['context'].get('prev_task_id') and (h:=r['context'].get('reviewed_sha') or r['context'].get('expected_head_sha')): reviewed[r['context']['prev_task_id']].append((r['created_at'],h))
name=lambda r: re.sub(r'^/','',str(r))
def ends(r):
    if r['task_type']=='implement' and b.never_started(dict(r,kind='implement')): return r['created_at']+.001
    if r['status'] in b.TERMINAL_STATUSES or r['status']=='needs_human': return r['status_changed_at'] or r.get('result_posted_at') or r['created_at']+1
    return None
# prefill the git cache with a few threads; the loop below then only reads it
from concurrent.futures import ThreadPoolExecutor
def _need(r):
    x=r['context']; br=x.get('base_branch') or default; e=ends(r)
    a=x.get('result_commit') or (min(reviewed[r['task_id']])[1] if reviewed[r['task_id']] else None)
    return [(h,br,t) for h,t in((x.get('admission_head_sha') or x.get('worktree_base_sha'),r['created_at']),(a,e)) if h and t]
_n=[n for r in rows if r['task_type']=='implement' and not b.never_started(dict(r,kind='implement')) for n in _need(r)]
for br in {n[1] for n in _n}|{default}: git.tip(br,END)
_n=list({('d',h,br,git.tip(br,t)):(h,br,t) for h,br,t in _n if '|'.join(map(str,('d',h,br,git.tip(br,t)))) not in cache}.values())
with ThreadPoolExecutor(4) as ex: list(ex.map(lambda n: delta(*n),_n))
cf.write_text(json.dumps(cache))
# facts per stored row, independent of the rule
for r in rows:
    x=r['context']; r['E']=ends(r); r['P']=x.get('pr_number'); r['inferred']=False
    r['idle']=r['task_type']=='implement' and b.never_started(dict(r,kind='implement'))
    a=r['automatic']
    if a is None: a=bool(re.match(r'fix-(review|test)-',r['task_id'])) and x.get('fix_round') is not None; r['inferred']=True
    r['auto']=bool(a)
    if r['task_type']!='implement': r['H']=x.get('reviewed_sha') or x.get('expected_head_sha'); continue
    br=x.get('base_branch') or default
    before=x.get('admission_head_sha') or x.get('worktree_base_sha'); after=x.get('result_commit') or (min(reviewed[r['task_id']])[1] if reviewed[r['task_id']] else None)
    r['S'],r['H']=before,after
    if r['idle']: r['ch']=False; continue
    d0=delta(before,br,r['created_at']) if before else (EMPTY if not r['P'] and not x.get('prev_task_id') else None)
    d1=delta(after,br,r['E']) if after else None
    r['ch']=(d0!=d1) if d0 and d1 else (False if after and after==before else None)
cf.write_text(json.dumps(cache))
merged=[json.loads(l) for l in open(f'{SP}/cut_s5/pr_{crew}.jsonl')]
lands=[(b.timestamp(m['at']),m['pr'],None) for m in merged if m['base']==default]
direct={m['pr'] for m in merged}
if variant=='carrier':
    g=collections.defaultdict(set)
    for l in json.load(open(SP+'/rf/landings.json')).get(crew,[]):
        if l['carrier']: g[(b.timestamp(l['at']) if isinstance(l['at'],str) else l['at'],l['pr'])].add(l['head'])
    for (t,p),hs in g.items():
        lands.append((t,p,frozenset(h2 for r in rows if (h2:=r.get('H')) and (r['P']==p or r.get('pr_number')==p) and r['task_type']=='implement' and any(h==h2 or contains(h,h2) for h in hs))))
# union-find in time order
up={}
def find(k):
    while up.setdefault(k,k)!=k: up[k]=up[up[k]]; k=up[k]
    return k
members=collections.defaultdict(list); late=[]
def join(a,c,why=None):
    a,c=find(a),find(c)
    if a==c: return
    if why and members[a] and members[c]: late.append((why,a,c))
    up[c]=a; members[a]+=members.pop(c,[])
step={}; info={}; usedby=collections.defaultdict(list)
def live(r,t,done):
    x=r['context']; c=x.get('cea_cascade'); word=('HOLD','STOP','PARK','HUMAN_GATE','HELD')
    if x.get('owner_conflict') or isinstance(c,dict) and c.get('human_gate_required') is True or any(x.get(k) in word for k in('owner_gate','owner_status')): return 'owner'
    return b.hold_at(dict(r,hold=''),t,done)
def aspr(r,t): return r['P'] or (r.get('pr_number') if r.get('result_posted_at') and r['result_posted_at']<=t else None)
def view(r,t,assume):
    done=r['E'] is not None and r['E']<=t; k=r['task_type']; i=info.get(r['task_id'],{}); x=r['context']
    if k=='implement':
        q=i['q']
        return Row(r['task_id'],find(('id',r['task_id'])),k,aspr(r,t),q.prev,q.names,i['takeover'],i['step'],r['created_at'],r['E'] if done else None,r['H'] if done else None,
            done and (assume if r['ch'] is None else r['ch']),not r['idle'],b.provider_family(r['dispatch_agent'] or '') or '', '',q.finding,q.design,live(r,t,done),q.prohibited,r['auto'],i['free'],r['S'],i['covered'],i.get('rebuild',False))
    v=(r['verdict'] or '') if done else ''
    if done and k=='test' and r['status']=='failed': v='fail'
    if done and r['status'] in('cancelled','timed_out','needs_human') and not v: return None
    try: fnd=b.canonical(json.loads(r.get('findings') or '[]')) if done else ''
    except ValueError: fnd=''
    return Row(r['task_id'],find(('id',r['task_id'])),'design' if v=='approve' and x.get('design_binding') else k,aspr(r,t),x.get('prev_task_id'),at=r['created_at'],end=r['E'] if done else None,head=r['H'],verdict=v,finding=fnd,hold=live(r,t,done))
def design_of(x):
    for s in (x,x.get('technical_extra_round') or {},(x.get('technical_extra_round') or {}).get('design_reconciliation') or {}):
        if isinstance(s,dict):
            for k in('design_ref','design_binding','design_review_task_id','design_decision_id','governing_design'):
                if s.get(k): return json.dumps(s[k],sort_keys=True)
    return ''
byissue=collections.defaultdict(list)
for r in rows:
    if r['task_type']=='implement' and (i:=r['context'].get('issue') or r['context'].get('issue_number')): byissue[str(i)].append(r)
advpr=collections.defaultdict(list); deslands=collections.defaultdict(list); _md={p:t for t,p,h in lands if h is None}
for r in rows:
    if r['task_type']!='implement' and (n:=r['P'] or r.get('pr_number')):
        if r['E'] and (r['verdict'] in('request_changes','fail') or r['task_type']=='test' and r['status']=='failed'): advpr[n].append(r['E'])
        x=r['context']
        if r['verdict']=='approve' and n in _md and ('design' in r['task_id'] or x.get('design_binding')): deslands[str(x.get('issue') or x.get('issue_number'))].append(_md[n])
def ask(p,t,stored,cite=None):
    x=p['context']; rq=b.request(dict(p,pr_number=None) if stored else dict(p,automatic=False),git.repo if hasattr(git,'repo') else None)
    q=Request(rq.id,rq.pr,rq.context_pr,rq.prev,rq.root if rq.root!=rq.id else None,tuple(n for n in rq.supersedes if n!=rq.id),rq.finding,design_of(x),True,p.get('auto',False),True,rq.prohibited,True,b.provider_family(x.get('agent_override') or x.get('implementer_agent') or '') or '',rq.risk==3,True,
              ('owner' if b._technical_refusal(x,tier3=rq.risk==3)=='owner_gate' else '') if not stored else b.hold_at(p,t,False))
    if cite: q=dc.replace(q,prev=cite,automatic=False,coordinator=True,finding='new '+q.id,design='new '+q.id,design_ok=True,family='')
    pr=q.pr or q.other_pr; known=lambda n: members.get(find(n)) and find(n)
    def look(ref):
        if isinstance(ref,int) or str(ref).isdigit(): return known(('pr',int(ref)))
        return known(('id',ref)) if ref in ids and ids[ref]['created_at']<t else None
    links={}; L={}
    if pr: links['pr']=known(('pr',pr))
    if q.prev: links['prev']=look(q.prev)
    if q.root: links['root']=look(q.root)
    for n in q.names:
        v=look(n)
        if v or not (isinstance(n,int) or str(n).isdigit()): links[f'sup:{n}']=v   # a PR without a stored row is no build
    q=dc.replace(q,names=tuple(int(n) if str(n).isdigit() else n for n in q.names))
    bs={v for v in links.values() if v}; recs=[r for v in bs for r in members[v] if r['created_at']<t and r['task_id']!=q.id]
    apr=lambda assume:[y for r in recs if (y:=view(r,t,assume))]
    pv=ids.get(q.prev); hp=pr or (pv and pv['created_at']<t and aspr(pv,t)) or next((n for n in q.names if isinstance(n,int)),None)
    head=x.get('admission_head_sha') if stored and pr else None
    if not head:
        c=[(r['E'],r['H']) for r in recs if r['E'] and r['E']<=t and r.get('H') and aspr(r,t)==hp]+[(r['created_at'],r['H']) for r in recs if r['task_type']!='implement' and r.get('H') and aspr(r,t)==hp]
        head=max(c)[1] if c else (pv or {}).get('H')
    used=set()
    for o in usedby.get(q.prev,()):
        if o['task_id']==q.id or o['idle']: continue
        done=o['E'] and o['E']<=t
        if done and o['ch'] is False: continue
        used.add(q.prev)
    tip=git.tip(default,t); nb=cf_=False
    iss=x.get('issue') or x.get('issue_number'); gone={pp for at,pp,hs in lands if at<t}
    unl=tuple(sorted({n for r in byissue.get(str(iss),()) if r['created_at']<t and r['task_id']!=q.id and r['E'] and r['E']<=t and r['ch'] is not False and (n:=aspr(r,t)) and (((info.get(r['task_id']) or {}).get('step') or 0)>=1 or any(a<=t for a in advpr[n])) and n not in gone})) if iss else ()
    if pv and pv.get('verdict')=='approve' and pv['task_type']=='review':
        if pr: cf_=memo(('x',head,tip),lambda: git.conflict(head,tip))
        elif not q.root and not q.names:
            br=next((r.get('branch') for r in reversed(recs) if r['task_type']=='implement' and aspr(r,t)==hp),None); st=x.get('admission_head_sha') or x.get('worktree_base_sha')
            nb=memo(('i',p.get('branch'),st,br,head,tip),lambda: git.independent(p.get('branch'),st,br,head,tip))
    g=x.get('fix_round_grant')
    L=[Landing(pp,at,hs) for at,pp,hs in lands if at<t]
    tried=[]
    for assume in (True,False):
        for n in ((nb,) if nb is not None else (True,False)):
            for c in ((cf_,) if cf_ is not None else (True,False)):
                f=Facts(t,links,head,tuple(L),frozenset(used),g if type(g) is int else 2,bool(n),bool(c),tip or '',unl,max((at for at in deslands.get(str(iss),()) if at<t),default=0))
                tried.append((decide(q,apr(assume),f),f,assume))
    f=tried[0][1]; full=dc.replace(q,unrelated=unl,automatic=False,coordinator=True,finding='new '+q.id,design='new '+q.id,design_ok=True,family='')
    alts={decide(full,apr(z),f).code for z in(True,False)}
    if cite: return sorted(alts)
    esc=''
    if '' not in alts and pr and links.get('pr'):   # next action: a named takeover of that PR
        e=dc.replace(full,pr=None,other_pr=None,root=None,names=(pr,)); fe=dc.replace(f,links={**{k:v for k,v in links.items() if k=='prev'},f'sup:{pr}':links['pr']})
        esc='/'.join(sorted({decide(e,apr(z),fe).code or 'ok' for z in(True,False)}))
    global ESC; ESC=esc
    cited=''
    if '' not in alts and 'round_needs:finding' in alts:
        c=sorted({(r['E'],r['task_id']) for r in recs if r['task_type']!='implement' and r['E'] and r['E']<=t and (r['verdict'] in('request_changes','fail') or r['task_type']=='test' and r['status']=='failed')},reverse=True)[:8]
        for _,i in c:
            if '' in ask(p,t,stored,i): cited=i; break
    return q,links,tried,sorted(alts),cited
ESC=''
def form(q,a,f,rs):
    """Fields the poster would have had to add: the answer with only what was really sent."""
    r=decide(q,rs,f); return r.code
saved=collections.defaultdict(list)
for i,l in enumerate(open(H/'replay_payloads_1092/refused.jsonl'),1):
    it=json.loads(l); m=re.search(r'--project[= ]+([\w-]+)',it.get('command','')); n=m[1] if m else it.get('project_dir','').split('-instances-')[-1]
    n={'agent-crew':'agent_crew','athena-ops':'athena','-home-truhojun-work-alpha-engine':'alpha_engine','-home-truhojun-alfred':'alfred'}.get(n,n); saved[n].append(dict(it,number=i))
ev=[(r['created_at'],1,r) for r in rows]+[(b.timestamp(i['at']),2,i) for i in saved[crew] if i.get('at')]
if os.path.exists(f'case_{crew}.json'): ev+=[(b.timestamp(x.get('at') or '2026-12-31T04:06:59Z'),3,x) for x in json.load(open(f'case_{crew}.json'))]
ev+=[(r['result_posted_at'],0,r) for r in rows if r.get('pr_number') and r.get('result_posted_at')]
out=[]; T0=time.time()
for t,kind,r in sorted(ev,key=lambda e:(e[0],e[1])):
    if kind==0:

        join(('id',r['task_id']),('pr',r['pr_number']),r['task_id']); continue
    if kind==1 and r['task_type']!='implement':
        x=r['context']; me=('id',r['task_id']); find(me); members[me].append(r); info[r['task_id']]={}
        pr=x.get('pr_number'); pv=x.get('prev_task_id')
        if pr: join(('pr',pr),me)
        elif pv in ids and pv in info: join(('id',pv),me)
        continue
    stored=kind==1; p=r if stored else None; res=dict(id=r['task_id'] if stored else f"saved-{r.get('number')}",stored=stored,at=t)
    if kind==3: res=dict(id='case-'+r['name'],stored=False,at=t,cause='',gate=1,old='required case'); p=dict(r['request'],created_at=t,auto=False)
    elif not stored:
        ans=r.get('answer','').replace(chr(92),'')
        res['cause']=b.cause(r.get('answer','')); res['gate']=ans.count('LINEAGE_HUMAN_GATE'); res['old']=' '.join(ans.split())[:600]
        p=b.saved_request(r) if ans.count('LINEAGE_HUMAN_GATE') else None
        if not p: res.update(out='na',why='no stored request' if res['gate'] else 'not a lineage refusal'); (out.append(res) if t>=START else None); continue
        p=dict(p,created_at=t,auto=False)
    try: q,links,tried,alt,cited=ask(p,t,stored)
    except Exception as e:
        res.update(out='na',why='bad request '+type(e).__name__+str(e)[:80]); out.append(res) if t>=START else None
        if stored: info[r['task_id']]=dict(q=Request(r['task_id'],prev=r['context'].get('prev_task_id')),takeover=False,step=0,free=None,covered=''); find(('id',r['task_id'])); members[find(('id',r['task_id']))].append(r)
        continue
    a,f,_=tried[0]; codes={(x[0].code,x[0].step is None) for x in tried}
    res.update(esc=ESC,cited=cited,task=q.id,code=a.code,block=str(a.block),step=a.step,would=a.would,rounds=a.rounds,takeover=a.takeover,rebuild=a.rebuild,free=bool(a.free),cov=a.covered,auto=q.automatic,pr=q.pr or q.other_pr,prev=q.prev,root=q.root,names=list(q.names),links={k:str(v) for k,v in links.items()},finding=bool(q.finding),design=bool(q.design),alt=alt,head=f.head,prevhead=(ids.get(q.prev) or {}).get('H'),pverdict=(ids.get(q.prev) or {}).get('verdict'),ptype=(ids.get(q.prev) or {}).get('task_type'),pstatus=(ids.get(q.prev) or {}).get('status'),tier3=q.tier3,inferred=bool(stored and r['inferred']),issue=p['context'].get('issue'),ch=r['ch'] if stored else None,fam=q.family,status=r['status'] if stored else '')
    sett=len(codes)==1; res['codes']=sorted(c[0] or 'ok' for c in codes)
    res['out']='na' if not sett else ('same' if stored==(not a.code) else 'newly_refused' if stored else 'newly_admitted')
    if not sett: res['why']='missing digest or git fact'
    if t>=START: out.append(res)
    if stored:
        me=('id',q.id); find(me); 
        order=[links.get('pr')]+([links.get('prev')] if not links.get('pr') and a.build!=q.id or not links.get('pr') and a.code else [])+([links.get('root')] if not (q.pr or q.other_pr) else [])+[v for k,v in links.items() if k[:3]=='sup']
        order=[o for o in order if o]
        if a.code!='lineage_conflict' or not order:
            for o in order: join(o,me)
        else: join(order[0],me)
        if q.pr or q.other_pr: join(('pr',q.pr or q.other_pr),me,q.id)
        members[find(me)].append(r); info[q.id]=dict(q=q,takeover=a.takeover,step=a.step if a.step is not None else a.would,free=a.free,covered=a.covered,rebuild=a.rebuild)
        if q.prev: usedby[q.prev].append(r)
        res['build']=str(find(me))
cf.write_text(json.dumps(cache))
json.dump(dict(rows=out,late=[(w,str(x),str(y)) for w,x,y in late]),open(f'{SP}/cut_s5/out_{variant}_{crew}.json','w'))
n=collections.Counter((('stored' if o['stored'] else 'refusal'),o['out']) for o in out)
print(crew,variant,round(time.time()-T0),'s',dict(n),'late joins',len(late),'codes',dict(collections.Counter(o['code'] for o in out if o['out']=='newly_refused')),'na',dict(collections.Counter(o['why'] for o in out if o['out']=='na')))
