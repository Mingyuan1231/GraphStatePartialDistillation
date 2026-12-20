"""Reproduce Fig. 2 from the archived Primary7 enumeration and the zero-noise check."""
import csv
import math
from pathlib import Path

import numpy as np
import contourpy
import reportlab
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


here = Path(__file__).resolve().parent
out = here.parents[1]/'plot'/'paper_figures'
out.mkdir(parents=True, exist_ok=True)
fonts = Path(reportlab.__file__).parent/'fonts'
for f,s in [('Vera','Vera.ttf'),('Bold','VeraBd.ttf'),('Italic','VeraIt.ttf')]:
    pdfmetrics.registerFont(TTFont(f,str(fonts/s)))
ink,muted,light = '#172e40','#486071','#d5dfe4'
blue,rust = '#00699f','#ac440e'


def table(name):
    with (here / 'data' / name).open(encoding='utf8', newline='') as stream:
        yield from csv.DictReader(stream)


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


def primary_example():
    # The exhaustive example lies halfway between the first two noise rows.
    ex,=table('primary_example.csv')
    f0,fa,p=(float(ex[k]) for k in ('F0','FA','p'))
    assert (f0,fa,p)==(.8,.85,.001)
    return ex,round(100*fa)-80,p/.002


def primary():
    orders=list(table('primary_orders_example.csv'))
    f=np.array([float(a['fidelity']) for a in orders])
    assert len(f)==math.factorial(7) and np.all(np.diff(f)>=0)
    n=len(f)
    split=np.count_nonzero(f<=.8)
    block=map_grid(list(table('four_graphs.csv')),'primary7')
    ex,i,j=primary_example()
    example=(i,j)
    assert n-split==int(ex['improving'])==896
    assert abs(f[0]-float(ex['Fmin']))<1e-12 and abs(f[-1]-float(ex['Fmax']))<1e-12
    assert ex['best']==ORDER_KEY[0][1]
    start('Primary_orders.pdf','Effect of check order on purification on Primary7',394)
    # Use exactly the same axes for (a) and (c) so each column represents
    # the same auxiliary fidelity in both maps.
    left,right=33,345
    upper,lower=234,30
    width,side,height=246,154,129
    line(3,196.5,505,196.5,light,.6)
    fidelity_range(block,example,left,upper,width,height)
    fidelity_distribution(f,split,right,upper,side,height)
    selection_gap(block,example,left,lower,width,height)
    optimal_orders(block,example,right,lower,side,height)
    c.showPage()
    c.save()


def fidelity_range(block,example,l,y,w,h):
    text(l-30,y+h+22,'(a)  Fidelity difference between sequences',9.65,bold=True)
    text(l,y+h+8,'Best − worst (percentage points)',8.5,muted)
    dx,dy=w/21,h/11
    field(block,'Fmin',RANGE_SCALE,l,y,w,h)
    # Mark category changes between sampled cells, without interpolating a threshold.
    for key in ['Fmax','Fmin']:
        path=c.beginPath()
        for row in range(11):
            flags=[float(block[k,row][key])>.8 for k in range(21)]
            edge=flags.index(True)
            assert flags==[False]*edge+[True]*(21-edge)
            x=l+dx*edge
            cy=noise_y(row,y,h)
            (path.lineTo if row else path.moveTo)(x,cy+dy/2)
            path.lineTo(x,cy-dy/2)
        c.setStrokeColor(color('#031425'))
        c.setLineWidth(1.16)
        c.drawPath(path)
    contours(block,'Fmin',l,y,w,h,PRIMARY_RANGE,example,size=9.3,lw=1.12)
    # Match the three region names to the dark steps, leaving white for contour levels.
    region='#020c17'
    label_y=noise_y(6.42,y,h)
    text(l+dx*3.22,label_y-3.45,'None',9.8,region,'c',True)
    text(l+dx*15.38,label_y-3.45,'All',9.8,region,'c',True)
    c.saveState()
    c.translate(l+dx*11.12,noise_y(6.75,y,h))
    c.rotate(-math.degrees(math.atan(dy/dx)))
    text(0,-3.15,'Some',9.0,region,'c',True)
    c.restoreState()


def fidelity_distribution(f,split,left,y,w,h):
    n=len(f)
    right=left+w
    text(left-33,y+h+22,'(b)  Fraction of purifying sequences',9.55,bold=True)
    desc=f'Output fidelity for {n:,} sequences at'
    text(left-8,y+h+8,desc,8.35,muted)
    diamond(left-8+pdfmetrics.stringWidth(desc,'Vera',8.35)+6.6,y+h+11)
    X=lambda j:left+(right-left)*j/n
    Y=lambda v:y+h*(v-.735)/.098
    box(X(split),y,right-X(split),h,'#e5f4f9','#e5f4f9',0)
    for v in (.74,.76,.78,.80,.82):
        if v==.80: c.setDash(3,1.8)
        if v==.74:
            # Keep the lower extreme legible on the lowest guide.
            line(left,Y(v),left+18,Y(v),light,.72)
            line(left+49,Y(v),right,Y(v),light,.72)
        else:
            line(left,Y(v),right,Y(v),ink if v==.80 else light,.72)
        c.setDash()
        text(left-5,Y(v)-2.6,f'{v:.2f}',8.1,ink,'r')
    text(left+2,Y(.8)+4,'Input',8,ink)
    for frac in (0,.25,.5,.75,1):
        text(X(n*frac),y-12,str(round(frac*100)),8.1,muted,'c')
    text(X(n/2),y-27,'Sequences sorted by fidelity (%)',8.5,ink,'c')
    for a,b,col in [(0,split,rust),(split,n,blue)]:
        path=c.beginPath()
        path.moveTo(X(a),Y(f[max(0,a-1)]))
        for j in range(a,b):
            if j==a or abs(f[j]-f[j-1])>1e-13:
                path.lineTo(X(j),Y(f[max(0,j-1)]))
                path.lineTo(X(j),Y(f[j]))
        path.lineTo(X(b),Y(f[b-1]))
        c.setStrokeColor(color(col))
        c.setLineWidth(1.65)
        c.setLineJoin(1)
        c.drawPath(path)
    circ(left,Y(f[0]),2.5,rust,rust)
    circ(right,Y(f[-1]),2.5,blue,blue)
    text(right-5,Y(f[-1])+2.9,f'{f[-1]:.3f}',8,blue,'r',True)
    text(left+21,Y(f[0])-2.8,f'{f[0]:.3f}',8,rust,'l',True)
    middle=min((X(split)+right)/2,right-13.85)
    text(middle,y+h*.39,f'{100*(n-split)/n:.1f}%',8.13,blue,'c',True)
    text(middle,y+h*.39-9.4,'purify',8.2,blue,'c')


def selection_gap(block,example,left,y,w,h):
    text(left-30,y+h+22,'(c)  PairMoment gap to the optimum',9.65,bold=True)
    text(left,y+h+8,'Best − PairMoment (percentage points)',8.5,muted)
    field(block,'pairs',GAP_SCALE,left,y,w,h)
    contours(block,'pairs',left,y,w,h,PRIMARY_GAP,example,size=8.85,lw=1.08)

def palette(t,colors):
    i=min(len(colors)-2,int(t*(len(colors)-1)))
    f=t*(len(colors)-1)-i
    return '#'+''.join(f'{round((1-f)*a+f*b):02x}' for a,b in zip(bytes.fromhex(colors[i]),bytes.fromhex(colors[i+1])))

# All gaps are absolute conditional-fidelity differences in percentage points.
RANGE_SCALE=((0,2,4,6,8,10),['dbedf7','609dc3','3f86b6','27689f','103759'])
# Primary7 has a maximum gap of 0.15441 pp. Both maps use linear scales.
GAP_SCALE=((0,.05,.10,.15,.20),['feeccf','d57130','c64c1a','ba3422','9e2425','781b30','421421'])

# Contour entries give the level in percentage points and a label guide
# (column, row) in zero-based grid coordinates, with p = 0 at row zero.
PRIMARY_RANGE=[(8,2.5,3.2),(6,7,7.9),(4,13.2,4.65),(2,16.9,4.65)]

PRIMARY_GAP=[(.03,12,6.75),(.06,14,3.3),(.09,9.4,2),(.12,12.4,1)]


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
            text(x+13,y+v-2.6,f'{t:.2f}' if 0<t<1 else f'{t:g}',7.9,ink)

def noise_y(j,y,h):
    # Grid rows run from p = 0 to 2%. The PDF origin is at the bottom left.
    return y+h*(10.5-j)/11

def field(block,key,scale,left,y,w,h):
    ticks,colors=scale
    assert np.allclose(ticks,np.linspace(0.,ticks[-1],len(ticks)))
    dx,dy=w/21,h/11
    for (i,j),a in block.items():
        value=100*(float(a['Fmax'])-float(a[key]))
        assert -1e-10<=value<=ticks[-1]
        shade=palette(max(value,0.)/ticks[-1],colors)
        box(left+dx*i,noise_y(j,y,h)-dy/2,dx,dy,shade,shade,.12)
    c.setStrokeColor(color(muted))
    c.setLineWidth(.46)
    c.rect(left,y,w,h,fill=0,stroke=1)
    for i in (0,5,10,15,20):
        x=left+dx*(i+.5)
        line(x,y,x,y-2,muted,.48)
        text(x,y-10.5,f'{.80+.01*i:.2f}',7.9,muted,'c')
    noise_label(left,y,h)
    for j in range(11):
        cy=noise_y(j,y,h)
        line(left-1.9,cy,left,cy,muted,.48)
        if j in (0,5,10):
            text(left-4,cy-2.6,f'{j*.2:.0f}%',7.9,muted,'r')
    scale_bar(left+w+5,y,h,scale)
    text(left+w/2,y-27,'Auxiliary fidelity',8.5,ink,'c')

# The key lists one representative per region, omitting the 3/4 reflection.
# The six entries are ordered as in the key. The primed variants
# exchange the final two checks with respect to their unprimed partners.
ORDER_KEY=[
    ("A", "7-6-3-5-4-1-2", '#abe0eb',ink,      10.25,2.4),
    ("B", "7-6-5-3-1-2-4", '#225b80','#ffffff',4.30,7.0),
    ("C", "3-1-2-4-5-7-6", '#e89e62',ink,      16.80,6.0),
    ("C'","3-1-2-4-5-6-7", '#a7481a','#ffffff',19.00,6.0),
    ("D", "1-2-3-4-5-6-7", '#ffdf9b',ink,      18.20,9.2),
    ("D'","1-2-3-4-5-7-6", '#95671c','#ffffff',14.50,9.0),
]


def ideal_order(row):
    """Check the displayed representatives against the exhaustive maximum at p=0."""
    edges = [(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(6,7)]
    fa = round(100*float(row['FA']))
    assert float(row['FA']) == fa/100 and float(row['F0']) == .8
    for code, (label, sequence, *_) in enumerate(ORDER_KEY):
        if label not in ('A', 'B'):
            continue
        # Rescale all graph-basis weights by a common factor to use integer arithmetic.
        weights = [4*127] + [1]*127
        for v in map(int, sequence.split('-')):
            masks = [0]
            for a,b in edges:
                if v in (a,b):
                    neighbor = b if a == v else a
                    masks += [m | (1 << (neighbor-1)) for m in masks]
            # An accepted check fixes the star center bit from the target label.
            # Its leaf bits shift precisely the neighboring target labels.
            identity = fa*(2*len(masks)-1)
            error = 100-fa
            center = 1 << (v-1)
            weights = [
                error*sum(weights[t ^ m] for m in masks)
                + (0 if t & center else (identity-error)*weights[t])
                for t in range(128)
            ]
        if abs(weights[0]/sum(weights) - float(row['Fmax'])) < 1e-12:
            return code
    raise ValueError(f"No optimal A or B at auxiliary fidelity {fa/100}")


def optimal_orders(block,example,left,y,w,h):
    text(left-33,y+h+22,'(d)  Optimal check sequences',9.55,bold=True)
    text(left-16,y+h+8,'The optimal sequence at each grid point',8.5,muted)
    # The three rows below the plot pair A/B, C/C' and D/D'.
    y+=45.5
    h-=45.5
    dx,dy=w/21,h/11
    X=lambda i:left+(i+.5)*dx
    Y=lambda j:noise_y(j,y,h)
    def fill(x,y,w,h,shade):
        c.setFillColor(color(shade))
        c.rect(x,y,w,h,fill=1,stroke=0)
    keys={seq:code for code,(_,seq,*_) in enumerate(ORDER_KEY)}
    codes=np.full((11,21),-1,dtype=int)
    for (i,j),a in block.items():
        if j==0:
            # Prefer A when both A and B maximize the fidelity at the ideal corner.
            codes[j,i] = ideal_order(a)
        else:
            codes[j,i]=keys[a['best']]
    assert np.all(codes >= 0)
    for j in range(11):
        start=0
        for end in range(1,22):
            if end==21 or codes[j,end]!=codes[j,start]:
                shade=ORDER_KEY[codes[j,start]][2]
                fill(left+dx*start,Y(j)-dy/2-.035,dx*(end-start)+.03,dy+.07,shade)
                start=end
    for code,(name,seq,shade,fg,i,j) in enumerate(ORDER_KEY):
        assert codes[round(j),round(i)]==code
        prime=name.endswith("'")
        size=5.84 if prime else 10.4
        text(X(i),Y(j)-.35*size,name,size,fg,'c',True)
        row,col=divmod(code,2)
        kx=left+w/2-75+82.5*col
        cy=y-36.8-13.85*row
        fill(kx,cy-5.5,12,11,shade)
        text(kx+6,cy-2.68,name,7.7,fg,'c',True)
        for pos,digit in enumerate(seq.split('-')):
            text(kx+19.2+7.45*pos,cy-2.93,digit,8.7,ink,'c',prime and pos>=5)
    c.setLineWidth(.46)
    c.setStrokeColor(color(muted))
    c.rect(left,y,w,h,fill=0,stroke=1)
    for i in (0,10,20):
        line(X(i),y,X(i),y-2,muted,.48)
        text(X(i),y-10.5,f'{.80+.01*i:.2f}',7.9,muted,'c')
    noise_label(left,y,h,offset=20.5)
    for j in (0,5,10):
        text(left-4,Y(j)-2.6,f'{j*.2:.0f}%',7.9,muted,'r')
    i,j=example
    diamond(X(i),Y(j))
    text(left+w/2,y-24.8,'Auxiliary fidelity',8.7,ink,'c')


if __name__ == '__main__':
    primary()
