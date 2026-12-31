/* C99 implementation of the maintained Track 1 constitutive equations.
 * Temperature-dependent parameters are evaluated by the Python models.
 * No compiler fast-math or approximation tables are required. */
#include <math.h>
#include <stddef.h>

#define PI 3.141592653589793238462643383279502884
#define MU0 (4.0e-7 * PI)

static inline double clamp(double x, double lo, double hi) {
    return fmin(fmax(x,lo),hi);
}

static inline double angular_switching_factor_c(double psi, double pin) {
    psi=clamp(psi,0.0,0.5*PI-1e-4);
    const double c=cos(psi),s=sin(psi);
    const double cp=fmax(c,1e-9),sp=fmax(s,0.0);
    const double sum=cbrt(cp*cp)+cbrt(sp*sp);
    const double f_sw=1.0/(sum*sqrt(sum));
    const double f_kond=1.0+1.5*tanh((1.0/fmax(c,0.15)-1.0)/1.5);
    pin=clamp(pin,0.0,1.0);
    return (1.0-pin)*f_sw+pin*f_kond;
}

static inline double sigmoid_stable_c(double x) {
    return 1.0/(1.0+exp(-clamp(x,-60.0,60.0)));
}
static inline double expit_c(double x) {
    /* LoopModel uses scipy.special.expit, not the clipped grain sigmoid. */
    if(x>=0.0) return 1.0/(1.0+exp(-x));
    const double y=exp(x);
    return y/(1.0+y);
}

typedef struct {
    int G;
    const double *H0,*theta,*weights;
    double width,pin,HA,jr,mu;
} Native;

static inline double grain_prob(double h0,double theta,double obliq2,
                                double drive,double width,double pin,int zero) {
    if(zero) return sigmoid_stable_c(-h0/width);
    const double psi=sqrt(obliq2+theta*theta);
    return sigmoid_stable_c((drive-h0*angular_switching_factor_c(psi,pin))/width);
}

void native_probs(int N,int G,const double *hp,const double *ht,
                  const double *H_sw_0,const double *theta_k,double dH_th,
                  double pin,double *out_probs) {
    for(int i=0;i<N;++i){
        const double H=hp[i],p=fabs(ht[i]),opp=fmax(-H,0.0);
        const double tot=hypot(opp,p);
        const double obliq=tot>1.0?atan2(p,fmax(opp,1e-3)):0.0;
        const int zero=H>=0.0 && p<=1.0;
        const double drive=(H<0.0 || p>1.0)?tot:-1e9;
        for(int g=0;g<G;++g)
            out_probs[(size_t)i*G+g]=grain_prob(H_sw_0[g],theta_k[g],
                obliq*obliq,drive,dH_th,pin,zero);
    }
}

static inline double native_tilt(double p,const Native *m) {
    const double q=p/fmax(m->HA,1.0);
    return 1.0/sqrt(1.0+q*q);
}
static inline double native_point(double h,double p,double tilt,
                                   const double *hot,const Native *m,double *fs) {
    const double opp=fmax(-h,0.0),tot=hypot(opp,p);
    const double obliq=tot>1.0?atan2(p,fmax(opp,1e-3)):0.0;
    const double obliq2=obliq*obliq;
    const int zero=h>=0.0 && p<=1.0;
    const double drive=(h<0.0 || p>1.0)?tot:-1e9;
    double f=0.0;
    for(int g=0;g<m->G;++g){
        double pg=grain_prob(m->H0[g],m->theta[g],obliq2,drive,m->width,m->pin,zero);
        if(hot) pg=fmax(pg,hot[g]);
        f+=pg*m->weights[g];
    }
    f=clamp(f,0.0,1.0);
    if(fs) *fs=f;
    return m->jr*tilt*(1.0-2.0*f)+MU0*(m->mu-1.0)*h;
}

/* For magnetizing axial fields the native source law uses the same
 * intrinsic self-demag probability regardless of H_parallel. */
static inline double native_zero_fraction(const Native *m){
    double f=0.0;
    for(int g=0;g<m->G;++g)
        f+=sigmoid_stable_c(-m->H0[g]/m->width)*m->weights[g];
    return clamp(f,0.0,1.0);
}
static inline double native_inversion_point(double h,double p,double tilt,
                                            const double *hot,const Native *m,double zero_f){
    if(!hot && h>=0.0 && p<=1.0)
        return m->jr*tilt*(1.0-2.0*zero_f)+MU0*(m->mu-1.0)*h;
    return native_point(h,p,tilt,hot,m,NULL);
}

void native_eval(int N,int G,const double *hp,const double *ht,const double *hot,
                 const double *H0,const double *theta,const double *weights,
                 double width,double pin,double HA,double jr,double mu,
                 double *out_j,double *out_fsw) {
    const Native m={G,H0,theta,weights,width,pin,HA,jr,mu};
    for(int i=0;i<N;++i){
        const double p=fabs(ht[i]);
        out_j[i]=native_point(hp[i],p,native_tilt(p,&m),
            hot?hot+(size_t)i*G:NULL,&m,out_fsw?out_fsw+i:NULL);
    }
}

int native_invert_batch(int N,int G,const double *b,const double *ht,
                        const double *hot,const double *guess,const double *H0,
                        const double *theta,const double *weights,double width,
                        double pin,double HA,double jr,double mu,double tol,
                        double *out_h,double *out_j) {
    const Native m={G,H0,theta,weights,width,pin,HA,jr,mu};
    int failed=0;
    const double zero_f=hot?0.0:native_zero_fraction(&m);
    for(int i=0;i<N;++i){
        const double p=fabs(ht[i]),tilt=native_tilt(p,&m);
        const double *ret=hot?hot+(size_t)i*G:NULL;
        double lo=-1e8,hi=1e8;
        double h=clamp(guess?guess[i]:(b[i]-native_inversion_point(0.0,p,tilt,ret,&m,zero_f))/(MU0*mu),lo,hi);
        double j=0.0,err=0.0;
        int converged=0,no_shrink=0;
        double ref_width=hi-lo;
        for(int k=0;k<104;++k){
            j=native_inversion_point(h,p,tilt,ret,&m,zero_f);
            err=MU0*h+j-b[i];
            const double abs_err=fabs(err);
            if(abs_err<=tol){converged=1;break;}
            if(err<0.0) lo=h;else hi=h;
            const double width=hi-lo;
            if(width<=0.6*ref_width){ref_width=width;no_shrink=0;}
            else ++no_shrink;
            const double dh=clamp(0.1*width,1e-3,25.0);
            /* Keep the finite-difference sample in the bracket, even
             * when its remaining width is smaller than the dh floor. */
            const double h_step=(h+dh<=hi)?h+dh:((h-dh>=lo)?h-dh:0.5*(lo+hi));
            double next=0.5*(lo+hi);
            if(h_step!=h){
                const double dj=(native_inversion_point(h_step,p,tilt,ret,&m,zero_f)-j)/(h_step-h);
                next=h-err/fmax(MU0+dj,0.1*MU0);
            }
            if(no_shrink>=2 || !(next>lo && next<hi)){
                h=0.5*(lo+hi);
                ref_width=width;
                no_shrink=0;
            }else h=next;
        }
        if(!converged) j=native_inversion_point(h,p,tilt,ret,&m,zero_f);
        if(!isfinite(j)||!isfinite(h)||fabs(MU0*h+j-b[i])>tol) failed=1;
        out_h[i]=h;out_j[i]=j;
    }
    return failed;
}

void native_tangent_batch(int N,int G,const double *hp,const double *ht,
                          const double *j_cur,const double *hot,const double *H0,
                          const double *theta,const double *weights,double width,
                          double pin,double HA,double jr,double mu,
                          double *out_nu,double *out_cross) {
    const Native m={G,H0,theta,weights,width,pin,HA,jr,mu};
    for(int i=0;i<N;++i){
        const double h=hp[i],p=fabs(ht[i]),tilt=native_tilt(p,&m);
        const double *ret=hot?hot+(size_t)i*G:NULL;
        const double h_kink=-p*1.0e-4;
        const double dj=fmax(h<=h_kink
            ? (j_cur[i]-native_point(h-1.0,p,tilt,ret,&m,NULL))/1.0
            : (native_point(h+1.0,p,tilt,ret,&m,NULL)-j_cur[i])/1.0,0.0);
        const double nu=clamp(1.0/(MU0+dj),1.0/(1e4*MU0),1.0/MU0);
        const double dp=(native_point(h,p+10.0,native_tilt(p+10.0,&m),ret,&m,NULL)-j_cur[i])/10.0;
        out_nu[i]=nu;out_cross[i]=-nu*dp/(MU0*mu);
    }
}

typedef struct {double br,scale,c,w,p0,pin,HA,mu;} Loop;
static inline double loop_fraction(double h,double p,const Loop *m){
    const double opp=fmax(-h,0.0);
    const double drive=hypot(opp,p);
    const double ang=atan2(fabs(p),opp);
    const double z=(drive/fmax(angular_switching_factor_c(ang,m->pin),0.25)/m->scale-m->c)/m->w;
    return clamp((expit_c(z)-m->p0)/(1.0-m->p0),0.0,1.0);
}
static inline double loop_tilt(double p,const Loop *m){
    const double q=p*MU0/m->HA;return 1.0/sqrt(1.0+q*q);
}
static inline double loop_point(double h,double p,double tilt,const double *hot,
                                const Loop *m,double *fs){
    double f=loop_fraction(h,p,m);
    if(hot) f=fmax(f,*hot);
    if(fs) *fs=f;
    return m->br*tilt*(1.0-2.0*f)+MU0*(m->mu-1.0)*h;
}

void loop_switched(int N,const double *hp,const double *ht,double br,double scale,
                   double c,double w,double p0,double pin,double HA,double mu,double *out){
    const Loop m={br,scale,c,w,p0,pin,HA,mu};
    for(int i=0;i<N;++i) out[i]=loop_fraction(hp[i],ht[i],&m);
}
void loop_eval(int N,const double *hp,const double *ht,const double *hot,
               double br,double scale,double c,double w,double p0,double pin,double HA,double mu,
               double *out_j,double *out_fsw){
    const Loop m={br,scale,c,w,p0,pin,HA,mu};
    for(int i=0;i<N;++i)
        out_j[i]=loop_point(hp[i],ht[i],loop_tilt(ht[i],&m),hot?hot+i:NULL,&m,out_fsw?out_fsw+i:NULL);
}
int loop_invert_batch(int N,const double *b,const double *ht,const double *hot,const double *guess,
                      double br,double scale,double c,double w,double p0,double pin,double HA,double mu,
                      double tol,double *out_h,double *out_j){
    const Loop m={br,scale,c,w,p0,pin,HA,mu};
    int failed=0;
    for(int i=0;i<N;++i){
        const double p=ht[i],tilt=loop_tilt(p,&m);
        const double *ret=hot?hot+i:NULL;
        double lo=-1e8,hi=1e8;
        double h=clamp(guess?guess[i]:(b[i]-loop_point(0.,p,tilt,ret,&m,NULL))/(MU0*mu),lo,hi);
        double j=0.,err=0.;
        int converged=0,no_shrink=0;
        double ref_width=hi-lo;
        for(int k=0;k<104;++k){
            j=loop_point(h,p,tilt,ret,&m,NULL);
            err=MU0*h+j-b[i];
            const double abs_err=fabs(err);
            if(abs_err<=tol){converged=1;break;}
            if(err<0.0) lo=h;else hi=h;
            const double width=hi-lo;
            if(width<=0.6*ref_width){ref_width=width;no_shrink=0;}
            else ++no_shrink;
            const double dh=clamp(0.1*width,1e-3,25.0);
            /* Keep the finite-difference sample in the bracket, even
             * when its remaining width is smaller than the dh floor. */
            const double h_step=(h+dh<=hi)?h+dh:((h-dh>=lo)?h-dh:0.5*(lo+hi));
            double next=0.5*(lo+hi);
            if(h_step!=h){
                const double dj=(loop_point(h_step,p,tilt,ret,&m,NULL)-j)/(h_step-h);
                next=h-err/fmax(MU0+dj,0.1*MU0);
            }
            if(no_shrink>=2 || !(next>lo && next<hi)){
                h=0.5*(lo+hi);
                ref_width=width;
                no_shrink=0;
            }else h=next;
        }
        if(!converged) j=loop_point(h,p,tilt,ret,&m,NULL);
        if(!isfinite(j)||!isfinite(h)||fabs(MU0*h+j-b[i])>tol) failed=1;
        out_h[i]=h;out_j[i]=j;
    }
    return failed;
}
void loop_tangent_batch(int N,const double *hp,const double *ht,const double *j_cur,
                        const double *hot,double br,double scale,double c,double w,double p0,
                        double pin,double HA,double mu,double *out_nu,double *out_cross){
    const Loop m={br,scale,c,w,p0,pin,HA,mu};
    for(int i=0;i<N;++i){
        const double h=hp[i],p=ht[i],tilt=loop_tilt(p,&m);
        const double *ret=hot?hot+i:NULL;
        const double h_kink=-p*1.0e-4;
        const double dj=fmax(h<=h_kink
            ? (j_cur[i]-loop_point(h-1.0,p,tilt,ret,&m,NULL))/1.0
            : (loop_point(h+1.0,p,tilt,ret,&m,NULL)-j_cur[i])/1.0,0.0);
        const double nu=clamp(1./(MU0+dj),1./(1e4*MU0),1./MU0);
        const double dp=(loop_point(h,p+10.0,loop_tilt(p+10.0,&m),ret,&m,NULL)-j_cur[i])/10.0;
        out_nu[i]=nu;out_cross[i]=-nu*dp/(MU0*mu);
    }
}
