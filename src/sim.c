// Replays one zone-day of real orders and couriers. A policy decides, every minute and for every waiting order,
// whether to offer it to the best courier now or to hold it. Times in minutes, distances in metres, money in euro.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define KS 14
#define NC 10
#define NF 20
typedef struct {double cour,cold,late,ctd,a_p,b_p,a_d,b_d,sig,decl,shadow,maxhold;int cap;double radius;} Par;
typedef struct {double on,off,x,y,t0,dn; int n,s[KS],k[KS]; double act;} Cr; // t0: start of current leg, dn: true finish of current stop
static double u01(unsigned long long h){h^=h>>33;h*=0xff51afd7ed558ccdULL;h^=h>>33;h*=0xc4ceb9fe1a85ec53ULL;h^=h>>33;return ((h>>11)+0.5)/9007199254740992.0;}
static double nrm(unsigned long long h){return sqrt(-2*log(u01(h*2+1)))*cos(6.283185307*u01(h*2+2));}
static double ds(double x,double y,double a,double b){return hypot(x-a,y-b);}
typedef struct {const double *to,*sx,*sy,*dx,*dy,*rd,*pr,*q; double *q50;int n;} Od;
static Par P; static Od O; static double*OUT;
static double legm(int k,double d){return k?P.a_p+P.b_p*d:P.a_d+P.b_d*d;}
static void startleg(Cr*c,double t,unsigned long long sd){int o=c->s[0],k=c->k[0];double X=k?O.sx[o]:O.dx[o],Y=k?O.sy[o]:O.dy[o];
  double L=legm(k,ds(c->x,c->y,X,Y))*exp(P.sig*nrm(sd*1000003ULL+(unsigned long long)o*2+k)-P.sig*P.sig/2);c->t0=t;double A=t+L;if(k){OUT[o*6+2]=fmax(0,O.rd[o]-A);if(A<O.rd[o])A=O.rd[o];}c->dn=A;}
// expected ready time given what is known now (food not picked up yet)
static double eready(int o,double now){(void)now;return O.q50[o];}
// expected cost of a route from now; also returns eta of pickup for order w and expected wait there
static double rcost(Cr*c,double now,int n,int*s,int*k,int w,double*eta,double*wt,double*endt,double*own){
  double x=c->x,y=c->y,t=c->n?c->t0:now,C=0,pk[KS];int po[KS],np=0;*own=0;
  for(int i=0;i<n;i++){int o=s[i];double X=k[i]?O.sx[o]:O.dx[o],Y=k[i]?O.sy[o]:O.dy[o];t+=legm(k[i],ds(x,y,X,Y));if(i==0&&c->n&&t<now+.5)t=now+.5;
    if(k[i]){double r=eready(o,now);if(o==w){*eta=t;*wt=r>t?r-t:0;}if(t<r)t=r;po[np]=o;pk[np++]=t;}
    else{double r=eready(o,now);double e=P.cold*fmax(0,t-r)+P.late*fmax(0,t-O.pr[o])+P.ctd*(t-O.to[o]);C+=e;if(o==w)*own=e;}
    x=X;y=Y;}
  *endt=t;return C+P.cour*P.shadow*(t-now);}
typedef struct{int c,pi,pj;double dl,eta,wt,added,oth;}Ins;
static int best(Cr*cr,int nc,double now,int o,int skip,Ins*b){ // cheapest place to add order o to any nearby courier's route
  int id[NC];double lb[NC];int m=0;
  for(int i=0;i<nc;i++){Cr*c=&cr[i];if(i==skip||now<c->on||now>c->off)continue;int ld=0;for(int j=0;j<c->n;j++)ld+=!c->k[j];if(ld>=P.cap)continue;
    double d=ds(c->x,c->y,O.sx[o],O.sy[o]);for(int j=0;j<c->n;j++){double X=c->k[j]?O.sx[c->s[j]]:O.dx[c->s[j]],Y=c->k[j]?O.sy[c->s[j]]:O.dy[c->s[j]];double e=ds(X,Y,O.sx[o],O.sy[o]);if(e<d)d=e;}
    if(d>P.radius)continue;d+=120*c->n;int j=m<NC?m++:(lb[NC-1]>d?NC-1:-1);if(j<0)continue;while(j>0&&lb[j-1]>d){lb[j]=lb[j-1];id[j]=id[j-1];j--;}lb[j]=d;id[j]=i;}
  int found=0;b[0].dl=b[1].dl=1e18;
  for(int q=0;q<m;q++){Cr*c=&cr[id[q]];double e,w,t0=now,own,base=0;if(c->n)base=rcost(c,now,c->n,c->s,c->k,-1,&e,&w,&t0,&own);
    Ins z;z.dl=1e18;int s[KS],k[KS],n=c->n;if(n+2>KS)continue;
    for(int i=(n>0);i<=n;i++)for(int j=i;j<=n;j++){int r=0;for(int a=0;a<=n;a++){if(a==i){s[r]=o;k[r++]=1;}if(a==j){s[r]=o;k[r++]=0;}if(a<n){s[r]=c->s[a];k[r++]=c->k[a];}}
      double eta=0,wt=0,te,ow,C=rcost(c,now,n+2,s,k,o,&eta,&wt,&te,&ow);if(C-base<z.dl){z.dl=C-base;z.c=id[q];z.pi=i;z.pj=j;z.eta=eta;z.wt=wt;z.added=te-t0;z.oth=C-base-ow-P.cour*P.shadow*(te-t0);}}
    if(z.dl<b[0].dl){b[1]=b[0];b[0]=z;found=1;}else if(z.dl<b[1].dl)b[1]=z;}
  return found;}
static void net(const float*w,int h,const double*f,double*out){double a[128],b[128];int p=0;
  for(int i=0;i<h;i++){double v=w[p+NF];for(int j=0;j<NF;j++)v+=w[p+j]*f[j];p+=NF+1;a[i]=v>0?v:0;}
  for(int i=0;i<h;i++){double v=w[p+h];for(int j=0;j<h;j++)v+=w[p+j]*a[j];p+=h+1;b[i]=v>0?v:0;}
  for(int i=0;i<2;i++){double v=w[p+h];for(int j=0;j<h;j++)v+=w[p+j]*b[j];p+=h+1;out[i]=v;}}
// mode 0 send now; 1 platform estimate with buffer th; 2 prediction quantile with buffer; 3 learned network; 4 true ready time with buffer; 5 cost rule: timing buffer plus the longest detour worth paying, growing while the order waits
// out per order: pick, drop, wait, send time, courier added minutes; log: transitions for learning
int simulate(int n,const double*to,const double*sx,const double*sy,const double*dx,const double*dy,const double*rd,const double*pr,const double*est,const double*Q,
  int nc,const double*con,const double*coff,const double*cx,const double*cy,const double*par,int mode,double th,int qi,const float*w,int h,double eps,unsigned long long seed,
  double*out,double*tot,double*actm,float*lf,int*lo,signed char*la,float*lx,int lmax){
  OUT=out;memcpy(&P,par,12*sizeof(double));P.cap=(int)par[12];P.radius=par[13];
  O.to=to;O.sx=sx;O.sy=sy;O.dx=dx;O.dy=dy;O.rd=rd;O.pr=pr;O.q=Q;O.n=n;O.q50=malloc(n*8);for(int i=0;i<n;i++)O.q50[i]=to[i]+Q[i*5+2];
  Cr*cr=calloc(nc,sizeof(Cr));for(int i=0;i<nc;i++){cr[i].on=con[i];cr[i].off=coff[i];cr[i].x=cx[i];cr[i].y=cy[i];}
  int*pend=malloc(n*sizeof(int)),np=0,nx=0,nl=0,done=0;double*nxt=malloc(n*8);int*dc=calloc(n,sizeof(int));char*rel=calloc(n,1);double*rl=calloc(n,8);
  double active=0;double t0=to[0],T=to[n-1]+240;
  for(double now=t0;now<T&&done<n;now+=1.0/3){
    for(int i=0;i<nc;i++){Cr*c=&cr[i];while(c->n&&c->dn<=now){int o=c->s[0],k=c->k[0];double L=0;c->x=k?sx[o]:dx[o];c->y=k?sy[o]:dy[o];
        if(k){out[o*6]=c->dn;}else{out[o*6+1]=c->dn;done++;}
        c->n--;memmove(c->s,c->s+1,c->n*sizeof(int));memmove(c->k,c->k+1,c->n*sizeof(int));double t=c->dn;if(c->n){ // record waiting at next pickup
          startleg(c,t,seed);}
        (void)L;}
      if(c->n){active+=1.0/3;actm[(int)now]+=1.0/3;}}
    while(nx<n&&to[nx]<=now){nxt[nx]=now;rl[nx]=0;pend[np++]=nx++;}
    int idle=0,on=0;for(int i=0;i<nc;i++)if(now>=cr[i].on&&now<=cr[i].off){on++;idle+=!cr[i].n;}
    int m=0;for(int a=0;a<np;a++){int o=pend[a];
      if(now<nxt[o]){pend[m++]=o;continue;}
      Ins b[2];if(!best(cr,nc,now,o,-1,b)){nxt[o]=now+1;pend[m++]=o;continue;}
      double el=now-to[o];int send=0;double f[NF];
      if(rel[o])send=1;
      else{int md=mode,qq=qi;double tt=th,de=par[14],gr=par[15];
        if(par[16]>0&&u01(seed*2654435761ULL+(unsigned long long)(now/par[16]))<.5){md=(int)par[17];tt=par[18];qq=(int)par[19];de=par[20];gr=par[21];} // live experiment: this window runs policy B
        double qv=to[o]+Q[o*5+qq];
        if(md==0)send=1;else if(md==1)send=b[0].eta>=est[o]-tt;else if(md==2)send=b[0].eta>=qv-tt;else if(md==4)send=b[0].eta>=rd[o]-tt;
        else if(md==5)send=b[0].eta>=qv-tt&&b[0].added-b[0].wt<=de+gr*el; // timing + match quality: do not pull a courier from far away unless the order has waited
        else{int near=0;for(int z=0;z<np;z++){int p=pend[z];if(p!=o&&ds(sx[p],sy[p],sx[o],sy[o])<600)near++;}
          double ride=legm(0,ds(sx[o],sy[o],dx[o],dy[o]));Cr*c=&cr[b[0].c];double g[NF]={el/10,(Q[o*5]-el)/10,(Q[o*5+1]-el)/10,(Q[o*5+2]-el)/10,(Q[o*5+3]-el)/10,(Q[o*5+4]-el)/10,(est[o]-now)/10,
            (b[0].eta-now)/10,b[0].dl/3,b[0].added/10,b[0].oth/3,b[1].dl<1e17?fmin((b[1].dl-b[0].dl)/3,3):3,c->n==0,c->n/6.0,near/5.0,np/50.0,on?(double)idle/on:0,on?fmin((double)np/on,2):2,(pr[o]-now-ride)/20,ride/10};
          memcpy(f,g,sizeof g);double v[2];net(w,h,f,v);send=v[1]>=v[0]-tt;
          if(eps>0&&u01(seed*7919+(unsigned long long)o*4099+(unsigned long long)(el*3+.5))<eps)send=u01(seed*104729+(unsigned long long)o*31+(unsigned long long)(el*3+.5))<.25;}
        if(el>=P.maxhold)send=1;
        if(mode==3&&nl<lmax&&eps>=0){for(int z=0;z<NF;z++)lf[nl*NF+z]=(float)f[z];lo[nl]=o;la[nl]=send;lx[nl*3]=b[0].oth;lx[nl*3+1]=b[0].added-b[0].wt;lx[nl*3+2]=now;nl++;}}
      if(!send){nxt[o]=now+1;pend[m++]=o;continue;}
      if(!rel[o]){rel[o]=1;rl[o]=now;}
      if(u01(seed*15485863ULL+(unsigned long long)o*97+dc[o])<P.decl){dc[o]++;nxt[o]=now+.67;pend[m++]=o;continue;} // courier declines the offer
      Cr*c=&cr[b[0].c];int s[KS],k[KS],r=0;for(int z=0;z<=c->n;z++){if(z==b[0].pi){s[r]=o;k[r++]=1;}if(z==b[0].pj){s[r]=o;k[r++]=0;}if(z<c->n){s[r]=c->s[z];k[r++]=c->k[z];}}
      int was=c->n;memcpy(c->s,s,sizeof(int)*r);memcpy(c->k,k,sizeof(int)*r);c->n=r;out[o*6+3]=rl[o];out[o*6+4]=now;out[o*6+5]=b[0].added;if(!was)startleg(c,now,seed);
    }np=m;}
  tot[0]=active;tot[1]=done;free(O.q50);free(cr);free(pend);free(nxt);free(dc);free(rel);free(rl);return nl;}
