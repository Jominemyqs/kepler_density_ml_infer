/* Evaluate one covariance component from the existing 6-column OU Gram matrix. */
#include <math.h>
#include <stdint.h>
double hier_component(int n, const double *gram, const double *ld,
                      const double *scales, const int32_t *quarter,
                      double sd, double fraction) {
    double total=0., a_q[18]={0.}, g_q[18]={0.};
    const double vi=sd*sd*(1.-fraction), vq=sd*sd*fraction;
    for (int e=0;e<n;e++) {
        const double *g=gram+36*e, *s=scales+4*e;
        double L[4][4]={{0}}, x[4]={0}, z[4]={0};
        double base=g[0]+ld[e], a=g[5], G=g[35];
        for (int i=0;i<4;i++){
            for (int j=0;j<=i;j++){
                double t=s[i]*s[j]*g[(1+i)*6+j+1]+(i==j);
                for (int k=0;k<j;k++) t-=L[i][k]*L[j][k];
                L[i][j]=i==j?sqrt(t):t/L[j][j];
            }
            double xi=g[(i+1)*6]*s[i], zi=g[(i+1)*6+5]*s[i];
            for(int k=0;k<i;k++){xi-=L[i][k]*x[k];zi-=L[i][k]*z[k];}
            x[i]=xi/L[i][i];z[i]=zi/L[i][i];
            base+=2.*log(L[i][i])-x[i]*x[i];
            a-=x[i]*z[i];G-=z[i]*z[i];
        }
        G=fmax(G,0.);
        double den=1.+vi*G;
        total+=base+log(den)-vi*a*a/den;
        a_q[quarter[e]]+=a/den;g_q[quarter[e]]+=G/den;
    }
    for(int i=0;i<18;i++)
        total+=log1p(vq*g_q[i])-vq*a_q[i]*a_q[i]/(1.+vq*g_q[i]);
    return -.5*total;
}

