"""Figures 1 and 3-7. Run python analysis/integer_grid/plot_four_graphs.py."""
from itertools import combinations
from pathlib import Path
from collections import defaultdict
import csv, math
import numpy as np
import contourpy
import reportlab
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
def graphs():
    edges = {
        'primary7': [(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(6,7)],
        'depth2_tree': [(i//2,i) for i in range(2,8)],
        'rgs_k6': list(combinations(range(1,7),2)) + [(u,u+6) for u in range(1,7)],
        'cluster_3x4': [(i,i+1) for i in range(1,13) if i%4] + [(i,i+4) for i in range(1,9)],
    }
    matrices = {}
    for name, pairs in edges.items():
        n = max(max(e) for e in pairs)
        adj = np.zeros((n,n), dtype=int)
        for i,j in pairs:
            adj[i-1,j-1] = adj[j-1,i-1] = 1
        matrices[name] = adj
    return matrices


here = Path(__file__).resolve().parent
out = here.parents[1]/'plot'/'paper_figures'
out.mkdir(parents=True,exist_ok=True)
fonts = Path(reportlab.__file__).parent/'fonts'
for f,s in [('Vera','Vera.ttf'),('Bold','VeraBd.ttf'),('Italic','VeraIt.ttf')]:
    pdfmetrics.registerFont(TTFont(f,str(fonts/s)))
ink,muted,light = '#172e40','#486071','#d5dfe4'
blue,rust,teal,purple = '#00699f','#ac440e','#008375','#82458c'

def table(name):
    with (here/'data'/name).open(encoding='utf8',newline='') as stream:
        yield from csv.DictReader(stream)

def start(name,title,h,width=510):
    global c
    c = Canvas(str(out/name),pagesize=(width,h),invariant=1,initialFontName='Vera')
    c.setAuthor('Mingyuan Wang and Stefan Krastanov')
    c.setTitle(title)

def text(x,y,s,k=9,col=ink,align='l',bold=False):
    c.setFillColor(color(col))
    c.setFont('Bold' if bold else 'Vera',k)
    {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[align](x,y,str(s))

def line(x,y,X,Y,col=muted,w=.75):
    c.setStrokeColor(color(col))
    c.setLineWidth(w)
    c.line(x,y,X,Y)

def circ(x,y,r,col,fill='#ffffff',w=1):
    c.setStrokeColor(color(col))
    c.setFillColor(color(fill))
    c.setLineWidth(w)
    c.circle(x,y,r,stroke=1,fill=1)

def box(x,y,w,h,col,fill='#ffffff',lw=.8):
    c.setStrokeColor(color(col))
    c.setFillColor(color(fill))
    c.setLineWidth(lw)
    c.rect(x,y,w,h,fill=1,stroke=1)

def node(x,y,i,col,bg):
    circ(x,y,7.4,col,bg)
    text(x,y-2.9,i,8.6,col,'c',True)


def repeater(cx,cy,r1,r2):
    return {i+1:(cx+r*math.cos(math.radians(120-60*i)),
                 cy+r*math.sin(math.radians(120-60*i)))
            for i,r in enumerate([r1]*6+[r2]*6)}

def generator(x,y,center,leaves,auxiliary=False):
    # The generator index is a site label. On the star each Pauli acts on a_i.
    def glyph(x,y,value,size,font='Italic'):
        c.setFont(font,size)
        c.setFillColor(color(ink))
        c.drawString(x,y,value)
        return x+pdfmetrics.stringWidth(value,font,size)

    x=glyph(x,y,'L' if auxiliary else 'K',11.3)
    x=glyph(x+.2,y-2.8,str(center),7.7,'Vera')
    x=glyph(x+3,y,'=',10.8,'Vera')+3.4
    for op,i in [('X',center)]+[('Z',v) for v in leaves]:
        x=glyph(x,y,op,11.3)
        if auxiliary:
            x=glyph(x+.1,y-2.7,'a',8.0)
            x=glyph(x,y-4.6,str(i),6.3,'Vera')
        else:
            x=glyph(x+.1,y-2.8,str(i),7.7,'Vera')
        x+=2.1
    assert x<259


def mechanism():
    start('Primary_pass.pdf','Target and auxiliary generators for a single stabilizer check',148)
    text(3,135,'(a)  A check on Primary7',9.5,bold=True)
    text(270,135,'(b)  Local gates and measurements',9.5,bold=True)
    line(260,5,260,144,light)
    center=5
    adj=graphs()['primary7']
    leaves=[int(j)+1 for j in np.flatnonzero(adj[center-1])]
    assert leaves==[3,4,6]
    pos={1:(11,96),2:(33,96),3:(57,114),4:(57,78),
         5:(81,96),6:(105,96),7:(127,96)}
    # Keep the star and its support on the target vertically aligned.
    star={i:(pos[i][0],pos[i][1]-64) for i in [center]+leaves}
    for y,label,col,aux in [(96,'Target',blue,False),(32,'Auxiliary star',rust,True)]:
        text(145,y+7,label,8.7,col,bold=True)
        generator(145,y-9,center,leaves,aux)
    for i,j in combinations(pos,2):
        if adj[i-1,j-1]:
            line(*pos[i],*pos[j],blue if 5 in (i,j) else '#8296a4',1.35)
    for i,xy in pos.items():
        node(*xy,i,blue if i in star else muted,'#dbeef7' if i in star else '#ffffff')
    for j in leaves:
        line(*star[j],*star[center],rust,1.35)
    for i,xy in star.items():
        node(*xy,i,rust,'#fbe8db')
    for x,s,center in [(270,'Center 5',True),(392,'Each leaf (3, 4, 6)',False)]:
        text(x+56,110,s,8.7,ink,'c',True)
        top,bot=87,56
        for yy,label,col,xend in [(top,'Target',blue,113),(bot,'Auxiliary',rust,93)]:
            text(x,yy-2.8,label,8,col)
            line(x+40,yy,x+xend,yy,col,1.05)
        cx=x+56
        line(cx,top,cx,bot,ink,1)
        circ(cx,bot if center else top,2.4,ink,ink)
        ty=top if center else bot
        circ(cx,ty,5.4,ink)
        line(cx-5,ty,cx+5,ty,ink,.9)
        line(cx,ty-5,cx,ty+5,ink,.9)
        box(x+84,bot-7,18,14,rust,'#fff6ec')
        text(x+93,bot-3,'X' if center else 'Z',8.6,rust,'c',True)
    text(387,22,'Keep the target on even parity',9,ink,'c')

    c.showPage()
    c.save()


def fault_propagation():
    """Pauli propagation through a single pair of wires in each Primary7 check."""
    adj=graphs()['primary7']
    example,=table('primary_example.csv')
    order=tuple(map(int,example['best'].split('-')))
    assert order==(7,6,3,5,4,1,2)
    delayed=(*order[:3],4,5,*order[5:])
    start('Primary_faults.pdf','From an auxiliary Pauli error to flipped stabilizer signs',166)
    line(3,83,507,83,light,.68)
    def pauli(x,y,p,col):
        box(x-6.7,y-6.7,13.4,13.4,col,col,.5)
        text(x,y-3.3,p,9.0,'#ffffff','c',True)

    def wires(y,j,p,center):
        top,bot=y+12,y-12
        text(13,top-3.1,j,9.0,blue,'r',True)
        c.setFillColor(color(rust))
        c.setFont('Italic',9.2)
        c.drawString(4,bot-2.7,'a')
        text(10,bot-4.8,j,6.7,rust)
        for offset,before in ((20,True),(105,False)):
            line(offset,top,offset+56,top,blue,1.08)
            line(offset,bot,offset+56,bot,rust,1.08)
            cx=offset+(39 if before else 16)
            line(cx,bot,cx,top,ink,1)
            circ(cx,bot if center else top,2.3,ink,ink)
            ty=top if center else bot
            circ(cx,ty,5.2,ink)
            line(cx-5,ty,cx+5,ty,ink,.95)
            line(cx,ty-5,cx,ty+5,ink,.95)
            if before:
                pauli(offset+15,bot,p,rust)
            else:
                pauli(offset+40,top,p,blue)
                pauli(offset+40,bot,p,rust)
        for dy in (-1.8,1.8):
            line(85,y+dy,96,y+dy,ink,1.04)

    def graph(x,y,site,marks):
        pos={1:(0,0),2:(22,0),3:(46,16),4:(46,-16),
             5:(70,0),6:(94,0),7:(116,0)}
        for i,j in combinations(pos,2):
            if adj[i-1,j-1]:
                a,b=pos[i]; u,v=pos[j]
                line(x+a,y+b,x+u,y+v,'#859da9',1.15)
        for i,(a,b) in pos.items():
            cx,cy=x+a,y+b
            if i in marks:
                circ(cx,cy,10.55,rust,'#ffffff',1.25)
            if i==site:
                circ(cx,cy,7.35,blue,blue)
                text(cx,cy-2.9,i,8.6,'#ffffff','c',True)
            else:
                node(cx,cy,i,muted,'#ffffff')

    for y,v,j,p,expected in [(111,7,6,'Z',{6}),(31,5,5,'X',{3,4,6})]:
        center=(v==j)
        assert center or adj[v-1,j-1]
        # The auxiliary controls the center CNOT. The retained qubit
        # controls the leaf CNOT. In either case the fault commutes
        # with the auxiliary measurement and transfers to the target.
        assert p==('X' if center else 'Z')
        flips={int(k)+1 for k in np.flatnonzero(adj[j-1])} if p=='X' else {j}
        assert flips==expected
        # Only later checks can detect the transmitted Pauli on an ideal input.
        other=delayed if center else tuple(8-k if k in (1,7) else k for k in order)
        assert flips.intersection(order[order.index(v)+1:])==({4} if center else {6})
        assert flips.isdisjoint(other[other.index(v)+1:])
        title='(a)  Check 7, auxiliary leaf' if not center else '(b)  Check 5, auxiliary center'
        text(3,y+37,title,9.5,ink,'l',True)
        text(249,y+37,p+' on target qubit '+str(j),9.15,ink,'c',True)
        text(437,y+37,'Label 6 flips' if not center else 'Labels 3, 4 and 6 flip',9.15,ink,'c',True)
        wires(y,j,p,center)
        graph(191,y,j,set())
        for dy in (-3.3,0,3.3):
            line(336,y+dy,350,y+dy,ink,1.05)
        graph(379,y,None,flips)
    c.showPage()
    c.save()


def diamond(x,y):
    r=2.8
    c.saveState()
    c.setFillColor(color(ink))
    c.setStrokeColor(color('#ffffff'))
    c.setLineWidth(.7)
    c.setLineJoin(1)
    path=c.beginPath()
    path.moveTo(x,y+r)
    path.lineTo(x+r,y)
    path.lineTo(x,y-r)
    path.lineTo(x-r,y)
    path.close()
    c.drawPath(path,fill=1,stroke=1)
    c.restoreState()


def purifying_share():
    """Equal weight for each complete order, with ideal CNOTs and readout."""
    start('Purifying_orders.pdf','Sequences that purify with ideal gates and readout',181)
    data=list(table('four_graphs.csv'))
    left,right=46,494
    X=lambda i:left+(right-left)*i/20
    Y=lambda v:31+140*v
    c.saveState()
    c.translate(11,(Y(0)+Y(1))/2)
    c.rotate(90)
    text(0,-3,'Fraction of purifying sequences',9.0,ink,'c')
    c.restoreState()
    for v in (0,.25,.50,.75,1):
        line(left,Y(v),right,Y(v),light,.64)
        text(left-6,Y(v)-2.9,f'{v:.0%}',8.6,ink,'r')
    for i in range(21):
        tick=i%2==0
        line(X(i),Y(0)-3.8,X(i),Y(0)-(6.3 if tick else 5.0),muted,.65)
        if tick:
            text(X(i),15,f'{(80+i)/100:.2f}',8.5,muted,'c')
    text((left+right)/2,2.7,'Auxiliary fidelity',9.4,ink,'c')
    text(50,156,'Ideal gates and readout',8.6,ink,'l',True)
    text(50,144,'Input fidelity 0.80',8.6,muted)
    colors=(blue,purple,rust,teal)
    dashes=((),(4,2.1),(),(6,2.3))
    def mark(k,x,y):
        col=colors[k]
        if k==0:
            circ(x,y,2.65,col,'#ffffff',1.23)
        elif k==1:
            box(x-1.98,y-1.98,3.96,3.96,col,col,.45)
        elif k==2:
            path=c.beginPath()
            path.moveTo(x,y+3.3)
            path.lineTo(x+3.05,y-2.32)
            path.lineTo(x-3.05,y-2.32)
            path.close()
            c.setFillColor(color(col))
            c.drawPath(path,fill=1,stroke=0)
        else:
            marker(x,y,'cross',col)
    series=[]
    for k,(name,title) in enumerate(titles):
        block=map_grid(data,name)
        pts=[]
        for i in range(21):
            r=block[i,0]
            assert int(r['cell'])==i+1 and float(r['p'])==0
            assert int(r['total'])==math.factorial(7 if k<2 else 12)
            pts.append(int(r['improving'])/int(r['total']))
        assert pts[0]==0 and pts[-1]==1 and pts==sorted(pts)
        series.append(pts)
    for v in (0,1):
        ids=[i for i in range(21) if sum(p[i]==v for p in series)>1]
        line(X(min(ids)),Y(v),X(max(ids)),Y(v),muted,1.0)
        for i in ids: circ(X(i),Y(v),1.42,muted,muted,.3)
    for k,pts in enumerate(series):
        col=colors[k]
        # Draw a shared flat segment only once, without moving tied values.
        a=next(i for i,u in enumerate(pts) if u>0)-1
        b=pts.index(1)
        while a>0 and sum(p[a]==0 for p in series)==1:
            a-=1
        while b<20 and sum(p[b]==1 for p in series)==1:
            b+=1
        path=c.beginPath()
        for i in range(a,b+1):
            (path.moveTo if i==a else path.lineTo)(X(i),Y(pts[i]))
        c.setStrokeColor(color(col))
        c.setDash(*dashes[k])
        c.setLineWidth(1.55)
        c.drawPath(path)
        c.setDash()
    for k,pts in enumerate(series):
        for i,v in enumerate(pts):
            if sum(p[i]==v for p in series)==1:
                mark(k,X(i),Y(v))
    # The legend occupies the space below the common high-fidelity plateau.
    box(360,48,134,103,'#ffffff','#ffffff',.1)
    for k,(name,title) in enumerate(titles):
        y=139-k*25
        c.setDash(*dashes[k])
        line(366,y,388,y,colors[k],1.55)
        c.setDash()
        mark(k,377,y)
        text(437,y-3.04,title,8.75)
        c.saveState()
        c.translate(412,y)
        c.scale(.42,.42)
        small_graph(name,0,0)
        c.restoreState()
    c.showPage()
    c.save()


def repeater_decision():
    start("Repeater_decision.pdf","From a greedy decision to the global fidelity gap on RGS-K6",331)
    c.saveState()
    c.translate(0,172)
    rows={r['case']:r for r in table('branches.csv') if float(r['FA'])==.90 and float(r['p'])==.002}
    text(3,146,'(a)  RGS-K6 after six checks',9.3,bold=True)
    text(171,146,'(b)  Effect of the seventh check on final fidelity',9.5,bold=True)
    pos=repeater(77,76,32,61)
    for i,j in [*combinations(range(1,7),2),*((i,i+6) for i in range(1,7))]:
        line(*pos[i],*pos[j],'#97aab7',1.05)
    for i,(x,y) in pos.items():
        col={7:ink,1:ink,2:ink,8:ink,3:ink,9:ink,4:rust,10:blue}.get(i)
        circ(x,y,8.5,col or muted,col or '#ffffff',1.05)
        text(x,y-3,i,9.1,'#ffffff' if col else ink,'c',bool(col))
    line(158,6,158,137,light)
    left,right=263,495
    X=lambda v:left+(float(v)-.72)*(right-left)/.16
    circ(177,126,2.9,ink,ink)
    text(185,123,'Immediate fidelity',8.6)
    line(282,126,301,126,muted,2.0)
    for x in (282,301):
        line(x,122,x,130,muted,1.3)
    text(307,123,'Final fidelity over all continuations',8.6)
    for k in range(72,89,4):
        x=X(k/100)
        if k!=80:line(x,27,x,104,light,.65)
        text(x,16,f'{k/100:.2f}',8.0,muted,'c')
    c.setDash(2.4,2)
    line(X(.8),27,X(.8),104,ink,.9)
    c.setDash()
    text(X(.8),107,'Input',8.3,ink,'c')
    line(left,27,right,27,light,.8)
    text((left+right)/2,3,'Conditional fidelity',8.6,ink,'c')
    for name,y,col,label in [('all',96,muted,'All sequences'),('common',77,ink,'After '+rows['common']['prefix'].replace('-',', ')),
                              ('next4',55,rust,'Core 4 (greedy)'),('next10',36,blue,'Leaf 10')]:
        r=rows[name]
        text(171,y-3,label,8.8,col,'l',name in ('next4','next10'))
        x,lo,hi=map(X,(r['prefix_F'],r['Fmin'],r['Fmax']))
        assert left<=lo<hi<=right
        line(lo,y,hi,y,col,2.2)
        for xx in (lo,hi):
            line(xx,y-3.8,xx,y+3.8,col,1.25)
        if name!='all':
            assert hi<x<right
            circ(x,y,3.1,col,col)
    c.restoreState()
    line(3,165,504,165,light,.72)
    block=map_grid(list(table('four_graphs.csv')),'rgs_k6')
    spread=((0,4,8,12,16,20),RANGE_SCALE[1])
    gap=((0,.1,.25,.5,1,2,2.5),GAP_SCALE[1])
    examples=[(i,j) for (i,j),r in block.items() if float(r['FA'])==.90 and float(r['p'])==.002]
    assert examples==[(10,1)]
    assert rows['common']['prefix']=='7-1-2-8-3-9'
    for v in (4,10):
        branch=rows[f'next{v}']
        assert branch['prefix']==rows['common']['prefix']+f'-{v}'
        assert int(branch['completions'])==math.factorial(5)
    assert float(rows['next4']['prefix_F'])>float(rows['next10']['prefix_F'])
    assert float(rows['next4']['Fmax'])<.8<float(rows['next10']['Fmax'])
    i,j=examples[0]
    ex=block[i,j]
    for k in ['Fmin','Fmax']:
        assert abs(float(ex[k])-float(rows['all'][k]))<1e-12
    # The top panels condition on a prefix. The heatmaps use full passes.
    assert sorted(map(int,ex['pairs_order'].split('-')[:6]))==list(range(7,13))
    w,h=190,98
    y=32
    panels=[(36,'Fmin','(c)  Best \u2212 worst (pp)',spread),
            (278,'pairs','(d)  PairMoment gap (pp)',gap)]
    for left,key,label,scale in panels:
        text(left+w/2,y+h+13,label,9.45,ink,'c',True)
        field(block,key,scale,left,y,w,h,axis=key=='Fmin')
        contours(block,key,left,y,w,h,REPEATER_LEVELS[key],(i,j),size=7.65,lw=.85)
        scale_bar(left+w+6,y,h,scale)
        text(left+w/2,4,'Auxiliary fidelity',9,ink,'c')
    c.showPage()
    c.save()


def marker(x,y,shape,col):
    if shape=='circle':
        circ(x,y,2.55,col,'#ffffff',1.18)
    elif shape=='square':
        box(x-2.15,y-2.15,4.3,4.3,col,col)
    elif shape=='triangle':
        tri=c.beginPath()
        tri.moveTo(x-3.25,y-2.35)
        tri.lineTo(x+3.25,y-2.35)
        tri.lineTo(x,y+3.35)
        tri.close()
        c.setFillColor(color(col))
        c.drawPath(tri,stroke=0,fill=1)
    elif shape=='cross':
        line(x-2.5,y-2.5,x+2.5,y+2.5,col,1.45)
        line(x-2.5,y+2.5,x+2.5,y-2.5,col,1.45)

titles=[('primary7','Primary7'),('depth2_tree','Binary tree'),('rgs_k6','RGS-K6'),('cluster_3x4','Cluster 3 × 4')]

def comparisons():
    groups=defaultdict(list)
    gaps=defaultdict(dict)
    # Separate close markers vertically without shifting the measured gaps.
    strategies=[('uniform_fidelity','Random',muted,'circle',5,3.8),
                ('immediate','One-step greedy',rust,'square',54,-3.8),
                ('look2','Two-step greedy',teal,'triangle',138,-3.8),
                ('pairs','PairMoment',blue,'cross',222,3.8)]
    for a in table('four_graphs.csv'):
        top=float(a['Fmax'])
        groups[a['graph']].append([top-float(a[key]) for key,*_ in strategies])
        if a['status']=='complete':
            k=(a['graph'],a['FA'],a['p'])
            for n in ('singles','pairs','triples'):
                gaps[n][k]=top-float(a[n])
    assert len(groups)==4 and all(len(g)==231 for g in groups.values())
    keep=set(gaps['pairs'])
    assert len(keep)==851
    start('Selection_by_graph.pdf','Fidelity gaps for moment models and sequence selection strategies',169)
    text(3,155,'(a)  Moments retained in the search',9.6,bold=True)
    text(233,155,'(b)  Sequence selection strategies',9.6,bold=True)
    line(222,3,222,146,light)
    c.saveState()
    c.translate(230,0)
    for _,s,col,shape,x,_ in strategies:
        marker(x,138,shape,col)
        text(x+6,135,s,8.1,ink)
    X = lambda v:89+v*(176/6)
    for v in range(7):
        line(X(v),29,X(v),124,light)
        text(X(v),17,str(v),8.1,muted,'c')
    text(177,3,'Mean gap (percentage points)',8.5,ink,'c')
    for i,(name,title) in enumerate(titles):
        y=114-i*25
        text(3,y-2.8,title,8.4)
        vals = 100*np.mean(groups[name],0)
        print(name,'mean gap in percentage points',vals)
        line(X(0),y,X(max(vals)),y,light,1)
        assert min(vals)>=0 and max(vals)<=6
        for v,(_,_,col,shape,_,dy) in zip(vals,strategies):
            marker(X(v),y+dy,shape,col)
    c.restoreState()
    c.saveState()
    c.translate(-288,0)
    left,right = 324,499
    X = lambda d:left+(right-left)*(math.log10(d)+2)/math.log10(2000)
    Y = lambda f:29+90*f
    for v in [.01,.1,1,10]:
        line(X(v),Y(0),X(v),Y(1),light,.6)
        text(X(v),17,str(v),8.1,muted,'c')
    text((left+right)/2,3,'Gap (percentage points)',8.5,ink,'c')
    for f in (0,.25,.5,.75,1):
        line(left,Y(f),right,Y(f),light,.6)
        text(left-5,Y(f)-2.6,str(round(100*f))+'%',7.9,ink,'r')
    for name,title,col,x,dash in [('singles','Singles',rust,291,(3,1.8)),
                                  ('triples','Triples',purple,455,(1,1.6)),
                                  ('pairs','PairMoment',blue,363,())]:
        c.setDash(*dash)
        line(x,138,x+13,138,col,1.65)
        text(x+16,135,title,8.4)
        assert set(gaps[name])==keep
        d = np.sort(list(gaps[name].values()))*100
        print(title,'median gap pp',np.median(d),'mean gap pp',np.mean(d))
        grid = np.geomspace(.01,20,501)
        path = c.beginPath()
        for j,a in enumerate(grid):
            (path.lineTo if j else path.moveTo)(X(a),Y(np.searchsorted(d,a,'right')/len(d)))
        c.setStrokeColor(color(col))
        c.setLineWidth(1.55)
        c.drawPath(path)
        c.setDash()
    c.restoreState()
    c.showPage()
    c.save()


def small_graph(name,cx,cy):
    if name=='primary7':
        pos=[(-40,0),(-24,0),(-8,14),(-8,-14),(8,0),(24,0),(40,0)]
    elif name=='depth2_tree':
        pos=[(0,17),(-23,0),(23,0),(-36,-17),(-10,-17),(10,-17),(36,-17)]
    elif name=='rgs_k6':
        pos=[(1.47*x,y) for x,y in repeater(0,0,12,24).values()]
    else:
        pos=[(21*(i%4-1.5),17*(1-i//4)) for i in range(12)]
    G=graphs()[name]
    pos=[(cx+x,cy+y) for x,y in pos]
    for i,j in combinations(range(len(pos)),2):
        if G[i,j]:line(*pos[i],*pos[j],muted,.9)
    for x,y in pos:
        circ(x,y,2.95,ink,'#d9edf7',.95)

def palette(t,colors):
    i=min(len(colors)-2,int(t*(len(colors)-1)))
    f=t*(len(colors)-1)-i
    return '#'+''.join(f'{round((1-f)*a+f*b):02x}' for a,b in zip(bytes.fromhex(colors[i]),bytes.fromhex(colors[i+1])))

# All gaps are absolute conditional-fidelity differences in percentage points.
RANGE_SCALE=((0,3,6,9,12,15),['dbedf7','609dc3','3f86b6','27689f','103759'])
GAP_SCALE=((0,.02,.05,.1,.2,.5,1),['feeccf','e28744','cf5a27','c94725','a82d1f','822033','421421'])

# Contour entries give the level in percentage points and a label guide
# (column, row) in zero-based grid coordinates, with p = 0 at row zero.
REPEATER_LEVELS={
    'Fmin': [(16,3,1.6),(12,6,4.8),(8,10,6),(4,16,6)],
    'pairs': [(.5,14.2,6),(1,10.4,7.3),(1.5,6,8.3),(2,2.3,9)],
}
ARRAY_RANGE=[(10,4,3),(8,6,5),(6,10,5),(4,14,5),(2,17,5)]
ARRAY_GAP={
    'depth2_tree': [(.1,11,6.9),(.2,6,5.8),(.3,7.75,4),(.5,3.5,2)],
    'cluster_3x4': [(.05,8.5,3.5),(.1,15,8.8),(.15,12,1.5),(.25,5.8,.55)],
}


def isolines(block,key,levels):
    """Compute contours in percentage points between grid centers in the exact fidelity data."""
    z=np.array([[max(0.,100*(float(block[i,j]['Fmax'])-float(block[i,j][key])))
                 for i in range(21)] for j in range(11)])
    # Evaluate the bilinear interpolant of the gaps, before applying any color scale.
    x=np.linspace(0,20,161)
    y=np.linspace(0,10,81)
    u=np.array([np.interp(x,np.arange(21),row) for row in z])
    v=np.array([np.interp(y,np.arange(11),col) for col in u.T]).T.copy()
    assert np.array_equal(v[::8,::8],z)
    gen=contourpy.contour_generator(x=x,y=y,z=v,name='serial',line_type='Separate')
    return [(level,gen.lines(level)) for level in levels]


def contours(block,key,left,y,w,h,labels,example=None,size=7.0,lw=.78):
    """Trace each labeled isoline continuously beneath the optional example marker."""
    def xy(p):
        return np.stack([left+(p[...,0]+.5)*w/21,noise_y(p[...,1],y,h)],axis=-1)
    curves=isolines(block,key,[v for v,i,j in labels])
    paths=[]
    texts=[]
    for (level,segments),(v,i,j) in zip(curves,labels):
        assert v==level and segments and 0<=i<=20 and 0<=j<=10
        pts=xy(np.vstack(segments))
        anchor=xy(np.array([i,j]))
        x0,y0=pts[np.argmin(np.linalg.norm(pts-anchor,axis=1))]
        s=f'{level:g}'
        texts.append((x0,y0,s,pdfmetrics.stringWidth(s,'Bold',size)/2+1.55))
        paths.extend(xy(seg) for seg in segments)
    c.saveState()
    # Only the numeric contour labels interrupt the isolines.
    clip=c.beginPath()
    clip.rect(left,y,w,h)
    for x0,y0,s,r in texts:
        assert left<x0-r<x0+r<left+w and y<y0-size*.63<y0+size*.63<y+h
        clip.rect(x0-r,y0-size*.63,2*r,size*1.26)
    c.clipPath(clip,stroke=0,fill=0,fillMode=0)  # Even-odd rule masks label interiors.
    c.setStrokeColor(color('#ffffff'))
    c.setLineWidth(lw)
    c.setLineJoin(1)
    for segment in paths:
        p=c.beginPath()
        p.moveTo(*segment[0])
        for point in segment[1:]:
            p.lineTo(*point)
        c.drawPath(p)
    c.restoreState()
    for x0,y0,s,r in texts:
        text(x0,y0-size*.34,s,size,'#ffffff','c',True)
    if example is not None:
        # Draw the opaque marker last. Only its footprint covers the contours.
        diamond(*xy(np.asarray(example)))


def map_grid(data,name):
    block={}
    for a in data:
        if a['graph']!=name:
            continue
        i=round((float(a['FA'])-.80)/.01)
        j=round(float(a['p'])/.002)
        assert 0<=i<21 and 0<=j<11 and (i,j) not in block
        assert float(a['F0'])==.8 and abs(float(a['FA'])-(80+i)/100)<1e-12
        assert abs(float(a['p'])-.002*j)<1e-12
        block[i,j]=a
    assert len(block)==231
    return block

def scale_bar(x,y,length,scale,horizontal=False):
    ticks,colors=scale
    for j in range(256):
        s=palette(j/255,colors)
        offset=length*j/256
        if horizontal:
            box(x+offset,y,length/256,5.5,s,s,.14)
        else:
            box(x,y+offset,8,length/256,s,s,.15)
    for j,t in enumerate(ticks):
        v=length*j/(len(ticks)-1)
        if horizontal:
            line(x+v,y,x+v,y-1.6,muted,.45)
            text(x+v,y-9.3,f'{t:g}',7.2,ink,'c')
        else:
            line(x+8,y+v,x+10.5,y+v,muted,.5)
            text(x+13,y+v-2.6,f'{t:g}',7.9,ink)

def noise_label(left, y, h, offset=23.3):
    label = 'Hardware noise '
    size = 8.5
    length = pdfmetrics.stringWidth(label, 'Vera', size)
    width = length + pdfmetrics.stringWidth('p', 'Italic', size)
    c.saveState()
    c.translate(left-offset, y+h/2)
    c.rotate(90)
    text(-width/2, 0, label, size)
    c.setFont('Italic', size)
    c.drawString(length-width/2, 0, 'p')
    c.restoreState()


def noise_y(j,y,h):
    # Grid rows run from p = 0 to 2%. The PDF origin is at the bottom left.
    return y+h*(10.5-j)/11

def field(block,key,scale,left,y,w,h,axis=False,compact=False):
    ticks,colors=scale
    stops=np.linspace(0.,1.,len(ticks))
    dx,dy=w/21,h/11
    for (i,j),a in block.items():
        value=100*(float(a['Fmax'])-float(a[key]))
        assert -1e-10<=value<=ticks[-1]
        shade=palette(float(np.interp(max(value,0.),ticks,stops)),colors)
        box(left+dx*i,noise_y(j,y,h)-dy/2,dx,dy,shade,shade,.12)
    c.setStrokeColor(color(muted))
    c.setLineWidth(.46)
    c.rect(left,y,w,h,fill=0,stroke=1)
    k=7.2 if compact else 7.9
    for i in (0,10,20):
        x=left+dx*(i+.5)
        line(x,y,x,y-2,muted,.48)
        text(x,y-10.5,f'{.80+.01*i:.2f}',k,muted,'c')
    if axis:
        noise_label(left,y,h)
        for j in range(11):
            cy=noise_y(j,y,h)
            line(left-1.9,cy,left,cy,muted,.48)
            if j in (0,5,10):
                text(left-4,cy-2.6,f'{j*.2:.0f}%',k,muted,'r')

def maps():
    data=list(table('four_graphs.csv'))
    names=dict(titles)
    start('Tree_cluster_maps.pdf','Order sensitivity and the PairMoment gap on the tree and cluster',234)
    text(194,221,'(a)  Best − worst (pp)',9.5,ink,'c',True)
    text(396,221,'(b)  PairMoment gap (pp)',9.5,ink,'c',True)
    w,h=146,78
    for name,y in [('depth2_tree',133),('cluster_3x4',30)]:
        text(45,y+62,names[name],9.1,ink,'c',True)
        small_graph(name,45,y+30)
        for x,key,scale in [(121,'Fmin',RANGE_SCALE),(323,'pairs',GAP_SCALE)]:
            block=map_grid(data,name)
            field(block,key,scale,x,y,w,h,axis=(key=='Fmin'))
            levels=ARRAY_RANGE if key=='Fmin' else ARRAY_GAP[name]
            contours(block,key,x,y,w,h,levels,size=7.25,lw=.8)
            scale_bar(x+w+6,y,h,scale)
    for x in (194,396):
        text(x,3,'Auxiliary fidelity',8.8,ink,'c')
    c.showPage()
    c.save()



if __name__=='__main__':
    mechanism()
    fault_propagation()
    repeater_decision()
    purifying_share()
    maps()
    comparisons()
