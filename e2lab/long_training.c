/* Training loop for M2, M4 and M5 used by long_training.py. One OpenMP thread per model.
   Forward RK4 rollout, hand-written reverse pass, gradient clipping, Adam and the Phase 22 validation score.
   Parameter order: log_k, then weight and bias of the three layers (355 numbers). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define B 32
#define E 5
#define NP (B*E)
#define H 16
#define PN 355
#define EPS 1e-8f
static const float DT=.05f,T2=.0625f;
/* params: [0]=log_k, W0[16][2], b0[16], W1[16][16], b1[16], W2[2][16], b2[2] */
typedef struct{float d[NP],w[NP],u[NP],y[NP],h1[H][NP],h2[H][NP],oa[NP],ob[NP];}Ev __attribute__((aligned(64)));
typedef struct{float q[6][B],v[6][B];}St __attribute__((aligned(64)));
#define W0 (p+1)
#define B0 (p+33)
#define W1 (p+49)
#define B1 (p+305)
#define W2 (p+321)
#define B2 (p+353)
static void net(const float*p,Ev*e){
 for(int i=0;i<H;i++){float a=W0[2*i],b=W0[2*i+1],c=B0[i];float*h=e->h1[i];for(int n=0;n<NP;n++)h[n]=tanhf(a*e->u[n]+b*e->y[n]+c);}
 for(int i=0;i<H;i++){float t[NP]__attribute__((aligned(64)));float c=B1[i];for(int n=0;n<NP;n++)t[n]=c;
  for(int j=0;j<H;j+=4){float a=W1[16*i+j],b=W1[16*i+j+1],g=W1[16*i+j+2],d=W1[16*i+j+3];const float*x=e->h1[j],*y=e->h1[j+1],*z=e->h1[j+2],*w=e->h1[j+3];for(int n=0;n<NP;n++)t[n]+=a*x[n]+b*y[n]+g*z[n]+d*w[n];}
  float*h=e->h2[i];for(int n=0;n<NP;n++)h[n]=tanhf(t[n]);}
 for(int n=0;n<NP;n++){e->oa[n]=B2[0];e->ob[n]=B2[1];}
 for(int j=0;j<H;j++){float a=W2[j],b=W2[16+j];const float*x=e->h2[j];for(int n=0;n<NP;n++){e->oa[n]+=a*x[n];e->ob[n]+=b*x[n];}}}
static void netb(const float*p,const Ev*e,const float*A,const float*C,float*g,float*ub,float*yb){
 float t[H][NP]__attribute__((aligned(64))),r[H][NP]__attribute__((aligned(64)));float*gW0=g+1,*gB0=g+33,*gW1=g+49,*gB1=g+305,*gW2=g+321,*gB2=g+353;
 float s0=0,s1=0;for(int n=0;n<NP;n++){s0+=A[n];s1+=C[n];}gB2[0]+=s0;gB2[1]+=s1;
 for(int j=0;j<H;j++){float a=W2[j],b=W2[16+j],x=0,y=0,z=0;const float*h=e->h2[j];for(int n=0;n<NP;n++){x+=A[n]*h[n];y+=C[n]*h[n];float q=(a*A[n]+b*C[n])*(1-h[n]*h[n]);t[j][n]=q;z+=q;}gW2[j]+=x;gW2[16+j]+=y;gB1[j]+=z;}
 memset(r,0,sizeof r);
 for(int i=0;i<H;i++)for(int j=0;j<H;j++){float a=W1[16*i+j],x=0;const float*h=e->h1[j],*q=t[i];float*o=r[j];for(int n=0;n<NP;n++){x+=q[n]*h[n];o[n]+=a*q[n];}gW1[16*i+j]+=x;}
 if(ub){memset(ub,0,4*NP);memset(yb,0,4*NP);}
 for(int j=0;j<H;j++){float a=W0[2*j],b=W0[2*j+1],x=0,y=0,z=0;const float*h=e->h1[j];float*o=r[j];for(int n=0;n<NP;n++){float q=o[n]*(1-h[n]*h[n]);o[n]=q;x+=q*e->u[n];y+=q*e->y[n];z+=q;}gW0[2*j]+=x;gW0[2*j+1]+=y;gB0[j]+=z;
  if(ub)for(int n=0;n<NP;n++){ub[n]+=a*o[n];yb[n]+=b*o[n];}}}
static float a0f(const float*p,float*h1,float*h2){for(int i=0;i<H;i++)h1[i]=tanhf(B0[i]);for(int i=0;i<H;i++){float s=B1[i];for(int j=0;j<H;j++)s+=W1[16*i+j]*h1[j];h2[i]=tanhf(s);}float s=B2[0];for(int j=0;j<H;j++)s+=W2[j]*h2[j];return s;}
static void a0b(const float*p,const float*h1,const float*h2,float c,float*g){float t[H],r[H]={0};g[353]+=c;for(int j=0;j<H;j++){g[321+j]+=c*h2[j];t[j]=c*W2[j]*(1-h2[j]*h2[j]);g[305+j]+=t[j];}
 for(int i=0;i<H;i++)for(int j=0;j<H;j++){g[49+16*i+j]+=t[i]*h1[j];r[j]+=W1[16*i+j]*t[i];}for(int j=0;j<H;j++)g[33+j]+=r[j]*(1-h1[j]*h1[j]);}
static void edges(const St*s,Ev*e){for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;float d=s->q[i+1][b]-s->q[i][b],w=s->v[i+1][b]-s->v[i][b];e->d[n]=d;e->w[n]=w;e->u[n]=d*d;e->y[n]=w*w;}}
static void field(const float*p,float K,float z,const St*s,Ev*e,St*k){edges(s,e);net(p,e);memcpy(k->q,s->v,sizeof s->v);memset(k->v,0,sizeof k->v);
 for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;float f=(K+e->oa[n]-z)*e->d[n]+e->w[n]*e->ob[n];k->v[i][b]+=f;k->v[i+1][b]-=f;}}
static void fieldb(const float*p,float K,float z,const Ev*e,const St*kb,St*sb,float*g,float*gK,float*gz){float f[NP],A[NP],C[NP],ub[NP],yb[NP];float x=0;
 for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;f[n]=kb->v[i][b]-kb->v[i+1][b];}
 for(int n=0;n<NP;n++){A[n]=f[n]*e->d[n];C[n]=f[n]*e->w[n];x+=A[n];}*gK+=x;*gz-=x;netb(p,e,A,C,g,ub,yb);
 memset(sb->q,0,sizeof sb->q);memcpy(sb->v,kb->q,sizeof sb->v);
 for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;float D=f[n]*(K+e->oa[n]-z)+2*e->d[n]*ub[n],W=f[n]*e->ob[n]+2*e->w[n]*yb[n];sb->q[i+1][b]+=D;sb->q[i][b]-=D;sb->v[i+1][b]+=W;sb->v[i][b]-=W;}}
#define NS (12*B)
static void ax(St*o,const St*a,float c,const St*b){float*x=(float*)o;const float*y=(const float*)a,*z=(const float*)b;for(int i=0;i<NS;i++)x[i]=y[i]+c*z[i];}
static void step(const float*p,float K,float z,const St*s,Ev*e,St*o){St k[4],t;field(p,K,z,s,e,k);ax(&t,s,.5f*DT,k);field(p,K,z,&t,e+1,k+1);ax(&t,s,.5f*DT,k+1);field(p,K,z,&t,e+2,k+2);ax(&t,s,DT,k+2);field(p,K,z,&t,e+3,k+3);
 float*x=(float*)o;const float*a=(const float*)s,*b=(float*)k,*c=(float*)(k+1),*d=(float*)(k+2),*f=(float*)(k+3);for(int i=0;i<NS;i++)x[i]=a[i]+DT/6*(b[i]+2*c[i]+2*d[i]+f[i]);}
static float sp(float x){return log1pf(expf(x));}
/* data: tr [nd][200][201][2][6], va [nd][4][8][51][2][6], sc [nd][2] */
void train(int M,int IT,const float*tr,const float*va,const float*sc,const int*di,const int*si,const float*fx,const float*lam,const int*I,const int*J,const float*P0,int nm,const int*marks,float*out,int*outb){
#pragma omp parallel for schedule(dynamic,1)
 for(int m=0;m<M;m++){
  Ev*ev=aligned_alloc(64,sizeof(Ev)*26);float p[PN],bp[PN],m1[PN]={0},m2[PN]={0};memcpy(p,P0+m*PN,sizeof p);memcpy(bp,p,sizeof p);double best=1e30,b1=1,b2=1;int bi=0,mk=0;
  const float*TR=tr+(size_t)di[m]*200*201*12,*VA=va+(size_t)di[m]*4*8*51*12,*S=sc+2*di[m];
  for(int it=1;it<=IT;it++){
   const int*ii=I+((size_t)si[m]*IT+(it-1))*B,*jj=J+((size_t)si[m]*IT+(it-1))*B;St ob[6],pr[6];
   for(int t=0;t<6;t++)for(int b=0;b<B;b++){const float*x=TR+((size_t)ii[b]*201+jj[b]+t)*12;for(int c=0;c<6;c++){ob[t].q[c][b]=x[c];ob[t].v[c][b]=x[6+c];}}
   float g[PN]={0},gK=0,gz=0,K=sp(p[0]),h1[H],h2[H],z=0;if(fx[m]>0)z=a0f(p,h1,h2);
   pr[0]=ob[0];for(int t=0;t<5;t++)step(p,K,z,pr+t,ev+4*t,pr+t+1);
   St sb;memset(&sb,0,sizeof sb);float c0=2.f/(S[0]*S[0]*B*60*T2),c1=2.f/(S[1]*S[1]*B*60*T2);
   for(int t=4;t>=0;t--){for(int c=0;c<6;c++)for(int b=0;b<B;b++){sb.q[c][b]+=c0*(pr[t+1].q[c][b]-ob[t+1].q[c][b]);sb.v[c][b]+=c1*(pr[t+1].v[c][b]-ob[t+1].v[c][b]);}
    St zr,kb,g4,g3,g2,g1,r;memset(&zr,0,sizeof zr);Ev*e=ev+4*t;
    ax(&kb,&zr,DT/6,&sb);fieldb(p,K,z,e+3,&kb,&g4,g,&gK,&gz);ax(&r,&sb,1,&g4);
    ax(&kb,&zr,DT/3,&sb);ax(&kb,&kb,DT,&g4);fieldb(p,K,z,e+2,&kb,&g3,g,&gK,&gz);ax(&r,&r,1,&g3);
    ax(&kb,&zr,DT/3,&sb);ax(&kb,&kb,.5f*DT,&g3);fieldb(p,K,z,e+1,&kb,&g2,g,&gK,&gz);ax(&r,&r,1,&g2);
    ax(&kb,&zr,DT/6,&sb);ax(&kb,&kb,.5f*DT,&g2);fieldb(p,K,z,e,&kb,&g1,g,&gK,&gz);ax(&sb,&r,1,&g1);}
   if(fx[m]>0)a0b(p,h1,h2,gz,g);
   if(lam[m]>0){Ev*e=ev+20;float nu[B]={0},de[B]={0};for(int t=0;t<6;t++){edges(ob+t,e+t);net(p,e+t);for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;float d=e[t].d[n];nu[b]+=d*(d*e[t].oa[n]+e[t].w[n]*e[t].ob[n]);de[b]+=d*d;}}
    float q[B];for(int b=0;b<B;b++){float D=de[b]+EPS;q[b]=2*lam[m]*nu[b]/(D*D*B);}
    for(int t=0;t<6;t++){float A[NP],C[NP];for(int i=0;i<E;i++)for(int b=0;b<B;b++){int n=i*B+b;float w=q[b]*e[t].d[n];A[n]=w*e[t].d[n];C[n]=w*e[t].w[n];}netb(p,e+t,A,C,g,0,0);}}
   g[0]=gK/(1+expf(-p[0]));
   double nn=0;for(int i=0;i<PN;i++)nn+=(double)g[i]*g[i];float cl=2/(sqrtf(nn)+1e-6f);if(cl>1)cl=1;b1*=.9;b2*=.999;float a1=.012/(1-b1),s2=sqrt(1-b2);
   for(int i=0;i<PN;i++){float x=g[i]*cl;m1[i]=.9f*m1[i]+.1f*x;m2[i]=.999f*m2[i]+.001f*x*x;p[i]-=a1*m1[i]/(sqrtf(m2[i])/s2+1e-8f);}
   if(it==1||it%20==0){K=sp(p[0]);z=fx[m]>0?a0f(p,h1,h2):0;St a,o;double L=0;
#define V(s,r,t) (VA+(((size_t)(s)*8+(r))*51+(t))*12)
    for(int b=0;b<B;b++){const float*x=V(b/8,b%8,0);for(int c=0;c<6;c++){a.q[c][b]=x[c];a.v[c][b]=x[6+c];}}
    for(int t=1;t<=50;t++){step(p,K,z,&a,ev,&o);a=o;if(t==5||t==25||t==50)for(int b=0;b<B;b++){const float*x=V(b/8,b%8,t);for(int c=0;c<6;c++){double e=(a.q[c][b]-x[c])/S[0],f=(a.v[c][b]-x[6+c])/S[1];L+=e*e+f*f;}}}
    L/=B*12*3;if(L<best){best=L;bi=it;memcpy(bp,p,sizeof p);}}
   if(mk<nm&&it==marks[mk]){memcpy(out+((size_t)m*nm+mk)*PN,bp,sizeof bp);outb[m*nm+mk]=bi;mk++;}
  }free(ev);
 }}
