import dataclasses as dc
from rule import *
# three takeovers' worth of history, then a revised design
def hist(design_at,extra=(),**k):
    rows=[]; t=0
    for i,(pr,take) in enumerate(((1,0),(2,1),(3,1))):
        t+=10; rows.append(Row(f'b{pr}','B',pr=pr,names=(pr-1,) if take else (),takeover=bool(take),step=3 if take else 0,at=t,end=t+1,head=f'h{pr}',changed=True,design=f'd{pr}',finding=f'f{pr}'))
        rows.append(Row(f'r{pr}','B','review',pr=pr,prev=f'b{pr}',at=t+2,end=t+3,head=f'h{pr}',verdict='request_changes'))
    rows+=extra
    q=Request('new',prev='r3',names=(3,),finding='new',design='d9',design_ok=True,coordinator=True); q=dc.replace(q,**k)
    return decide(q,rows,Facts(100,{'prev':'B','sup:3':'B'},'h3',design_at=design_at))
a=hist(0); assert a.code=='takeovers_spent',a
a=hist(33); assert a.code=='takeovers_spent',a           # merged at the refusal, not after it
a=hist(40); assert a.step==3 and a.rebuild,a             # merged after the last refusal: one more build
reb=(Row('b4','B',pr=4,names=(3,),takeover=True,rebuild=True,step=3,at=50,end=51,head='h4',changed=True,design='d9',finding='x'),Row('r4','B','review',pr=4,prev='b4',at=52,end=53,head='h4',verdict='request_changes'))
def after(design_at,q,links,head='h4'):
    rows=[]; t=0
    for pr,take in ((1,0),(2,1),(3,1)):
        t+=10; rows.append(Row(f'b{pr}','B',pr=pr,names=(pr-1,) if take else (),takeover=bool(take),step=3 if take else 0,at=t,end=t+1,head=f'h{pr}',changed=True))
    return decide(q,rows+list(reb),Facts(100,links,head,design_at=design_at))
a=after(90,Request('n2',prev='r4',names=(4,),finding='y',design='d10',design_ok=True,coordinator=True),{'sup:4':'B','prev':'B'}); assert a.code=='takeovers_spent',a  # once
a=after(40,Request('n3',pr=4,prev='r4',finding='y',coordinator=True),{'pr':'B','prev':'B'}); assert a.step==4 and not a.rebuild,a  # its own steps go on
# running row on another PR of the build, same head / other head
run=lambda s:(Row('run','B',pr=7,step=4,at=40,start=s),)
a=hist(45,run('h3')); assert a.code=='sibling_active',a
a=hist(45,run('zz')); assert a.code!='sibling_active',a
a=hist(45,(),hold='owner'); assert a.code=='held',a
print('7 rebuild/running checks + hold OK')
# free merge
def fm(steps,q=None,extra=(),rev='approve',base='m2',**kw):
    rows=[Row(f's{k}','B',pr=1,step=k,at=k*10+1,end=k*10+2,head='h',changed=True,family='x') for k in range(steps+1)]
    rows+=[Row('rv','B','review',pr=1,at=90,end=91,head='h',verdict=rev)]+list(extra)
    q=q or Request('fm',pr=1,prev='rv',coordinator=True); q=dc.replace(q,**kw)
    return decide(q,rows,Facts(100,{'pr':'B','prev':'B'},'h',conflict=True,base=base))
assert fm(6).free==('h','m2')
assert fm(6,coordinator=False).code=='not_authorized'
assert fm(3,tier3=True).code=='held'
assert fm(3,prohibited='external').code=='held'
assert fm(1,rev='request_changes').free is None
assert fm(1,extra=(Row('t','B','test',pr=1,at=92,end=93,head='h',verdict='fail'),)).free is None
assert fm(1,extra=(Row('t','B','test',pr=1,at=80,end=81,head='h',verdict='fail'),)).free
f1=Row('f1','B',pr=1,step=2,at=60,end=61,head='h0',changed=True,free=('g','m1'))
a=fm(1,extra=(f1,),rev='request_changes'); assert a.step==2,a        # a free row spends no step
assert fm(1,extra=(f1,)).free and fm(1,extra=(f1,),base='m1').free is None
print('free merge checks OK')

# r6 findings
def cap14(*extra):
    rows=[Row(f'c{i}','B',pr=3,step=4,at=i+1,end=i+1.5,head='h3',changed=True,takeover=i in(2,5),names=(f'n{i}',) if i in(2,5) else ()) for i in range(14)]
    return rows+[Row('r3','B','review',pr=3,at=30,end=31,head='h3',verdict='request_changes')]+list(extra)
RB=Row('rb1','B',pr=None,names=(3,),takeover=True,rebuild=True,step=3,at=50,design='d9',finding='x')
go=lambda q,rows,links,head='h2',**k: decide(q,rows,Facts(100,links,head,**k))
q4=Request('r4x',prev='rb1',finding='y',coordinator=True)
a=go(q4,cap14(RB),{'prev':'B'}); assert a.code=='takeovers_spent',a                    # running rebuild clears nothing
a=go(Request('rb2',prev='r3',names=(3,),finding='z',design='d10',design_ok=True,coordinator=True),cap14(RB),{'prev':'B','sup:3':'B'},design_at=90); assert a.code=='takeovers_spent',a   # no second one beside it
a=go(q4,cap14(dc.replace(RB,end=60,changed=False)),{'prev':'B'}); assert a.code=='takeovers_spent',a      # ended unchanged: still at the cap
a=go(q4,cap14(dc.replace(RB,end=60,changed=True)),{'prev':'B'}); assert a.step==4,a
h=[Row('r0','B',step=0,at=1,started=False,end=2,hold='owner')]
for q in(Request('x',pr=200,prev='r0'),Request('x',pr=200,root='r0')):
    a=go(q,h,{'pr':None,'prev':'B'} if q.prev else {'pr':None,'root':'B'}); print(q.prev,q.root,a.code)
    # 'pr': None here = exists without a stored row
    assert a.code=='held',a
D=Row('dr','D','design',pr=500,at=1,end=2,verdict='approve')
a=go(Request('x',prev='dr'),[D],{'prev':'D'}); assert a.step==0 and a.build=='x',a
a=go(Request('x',prev='dr'),[dc.replace(D,hold='owner')],{'prev':'D'}); assert a.code=='held',a
print('r6 checks OK')
# gpt r6
six=[Row(f's{k}','B',step=k,at=k+1,end=k+1.5,head='h',changed=True) for k in range(7)]
a=go(Request('x',pr=200,root='s0',coordinator=True),six,{'pr':None,'root':'B'},'n'); assert a.code=='rounds_spent',a
a=go(Request('x',pr=3,prev='r3',finding='q',coordinator=True),[Row('w','B',pr=3,step=1,at=1,started=False)]+cap14()[-1:],{'pr':'B'},'h3'); assert a.code=='sibling_active',a   # queued
for ch in (dc.replace(RB,end=60,changed=False),):
    a=go(Request('rb2',prev='r3',names=(3,),finding='z',design='d9',design_ok=True,coordinator=True),cap14(ch),{'prev':'B','sup:3':'B'},'h3',design_at=90); assert a.step==3 and a.rebuild,a
L=[dc.replace(RB,pr=4,end=60,changed=True,head='h4'),Row('n0','B',pr=4,step=0,at=70,end=71,head='h5',changed=True),Row('n1','B',pr=4,step=1,at=72,end=73,head='h6',changed=True),Row('nr','B','review',pr=4,at=74,end=75,head='h6',verdict='request_changes')]
a=go(Request('t9',prev='nr',names=(4,),finding='z',design='d11',design_ok=True,coordinator=True),cap14(*L),{'prev':'B','sup:4':'B'},'h6',landings=(Landing(4,65),),design_at=90); assert a.code=='takeovers_spent',a
a=go(Request('t9',pr=4,prev='nr',coordinator=True),cap14(*L),{'pr':'B'},'h6',landings=(Landing(4,65),)); assert a.step==2,a
A=[Row('a','B',pr=100,step=2,at=1,end=2,head='ha',changed=True),Row('b','B',pr=200,names=(100,),takeover=True,step=3,at=3,end=4,head='hb',changed=True)]
a=go(Request('o',pr=100,finding='z',coordinator=True),A,{'pr':'B'},'ha'); assert a.code=='round_needs:finding' and 'replaced' in a.block,a
a=go(Request('o',pr=200,finding='z',coordinator=True),A,{'pr':'B'},'hb'); assert a.step==4,a
print('gpt r6 checks OK')
